import io
import json

import pytest

torch = pytest.importorskip("torch")

from phm_design.io import digest
from phm_design.mechanism_network import build_classifier


def _candidate(name, channels, samples=128, status="ELIGIBLE"):
    return dict(component_id=name, status=status, channels=channels,
                relation_ids=["edge"], sample_count=samples)


def _plan(candidates=None, **fields):
    if candidates is None:
        candidates = [
            _candidate("slow_dynamics_ssm", ["b"]),
            _candidate("transient_tcn", ["a", "b"]),
            _candidate("multiscale_temporal", ["b", "a"]),
            _candidate("shared_group_encoder", ["a", "backup"]),
            _candidate("equipment_topology_gnn", ["a", "unused"]),
            _candidate("transient_tcn", ["unused"], 512, "REFUSED"),
        ]
    plan = dict(schema="phm.autogen.mechanism-selection.v1", task="classification",
                data_role="TRAIN", input_channels=["a", "b", "unused", "backup"],
                resource_limits={"max_parameters": 3000000, "max_latency_ms": 150.0},
                candidates=candidates)
    plan.update(fields)
    return {**plan, "plan_sha256": digest(plan)}


def test_classifier_trains_and_restores_from_json_and_numeric_weights():
    plan = _plan()
    model = build_classifier(plan, classes=3)
    topology = model.topology
    assert topology["parameters"] == sum(p.numel() for p in model.parameters())
    assert [b["component_id"] for b in topology["branches"]] == [
        "multiscale_temporal", "shared_group_encoder", "slow_dynamics_ssm", "transient_tcn"]
    assert topology["branches"][0]["indices"] == [1, 0]
    assert topology["plan_sha256"] == plan["plan_sha256"]
    x = torch.randn(4, 16, 4)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    before = [p.detach().clone() for p in model.parameters()]
    logits = model(x)
    assert logits.shape == (4, 3)
    torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1, 2, 1])).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    optimizer.step()
    assert any(not torch.equal(p, old) for p, old in zip(model.parameters(), before))
    payload = io.BytesIO()
    torch.save(model.state_dict(), payload)
    payload.seek(0)
    plan, topology = json.loads(json.dumps([plan, topology], allow_nan=False))
    restored = build_classifier(plan, classes=topology["classes"], hidden_size=topology["hidden_size"])
    restored.load_state_dict(torch.load(payload, weights_only=True), strict=True)
    assert topology == restored.topology
    model.eval()
    restored.eval()
    expected = model(x)
    x[..., 2] += 42
    torch.testing.assert_close(restored(x), expected, atol=0, rtol=0)


def test_duplicate_families_use_maximum_support_and_stable_tie_break():
    rows = [_candidate("transient_tcn", ["a"], 64),
            _candidate("transient_tcn", ["b"], 128),
            _candidate("transient_tcn", ["backup"], 128)]
    for candidates in (rows, rows[::-1]):
        branches = build_classifier(_plan(candidates), classes=2).topology["branches"]
        assert [b["channels"] for b in branches] == [["b"]]


def test_rejects_edited_plan_and_unusable_candidates():
    plan = _plan()
    plan["input_channels"].reverse()
    with pytest.raises(ValueError, match="DIGEST"):
        build_classifier(plan, classes=2)
    with pytest.raises(ValueError, match="NO_SUPPORTED"):
        build_classifier(_plan([_candidate("equipment_topology_gnn", ["a", "b"]),
                                _candidate("transient_tcn", ["a"], status="REFUSED")]), classes=2)
    with pytest.raises(ValueError, match="CHANNEL"):
        build_classifier(_plan([_candidate("transient_tcn", ["absent"])]), classes=2)
    with pytest.raises(ValueError, match="CHANNEL"):
        build_classifier(_plan(input_channels=["a", "a"]), classes=2)
    with pytest.raises(ValueError, match="PLAN"):
        build_classifier(_plan(data_role="VALIDATION"), classes=2)
    with pytest.raises(ValueError, match="PLAN"):
        build_classifier(_plan(task="reconstruction"), classes=2)


def test_classifier_checks_dimensions_and_full_parameter_budget():
    model = build_classifier(_plan(), classes=3)
    limit = model.topology["parameters"] - 1
    with pytest.raises(ValueError, match="PARAMETER"):
        build_classifier(_plan(resource_limits={"max_parameters": limit, "max_latency_ms": 150}),
                         classes=3)
    for args in (dict(classes=1), dict(classes=10**9), dict(classes=2, hidden_size=True),
                 dict(classes=2, hidden_size=10**9)):
        with pytest.raises(ValueError):
            build_classifier(_plan(), **args)
    for shape in ((3, 4), (3, 10, 5), (2, 0, 4)):
        with pytest.raises(ValueError):
            model(torch.randn(*shape))
