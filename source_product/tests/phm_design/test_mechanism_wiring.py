"""Physical ports and training-only transforms for assembled classifiers."""
import io
import json

import pytest

torch = pytest.importorskip("torch")

from phm_design.io import digest
from phm_design.mechanism_network import build_classifier


_GRAPH = "equipment_topology_gnn"
_CONTROL = "conditional_state_transition"
_FORMULA = "differentiable_physics"
_RESIDUAL = "physics_residual_learner"
_CHANNELS = ["run", "b", "span", "a"]
_MEAN, _SCALE = [1., 8., 4., 10.], [2., 4., 2., 5.]


def _row(name, relation="span_edge", samples=128):
    channels = _CHANNELS.copy()
    if name == _GRAPH:
        channels = ["a", "b", "span"]
        wiring = dict(owner="exchanger", nodes=channels.copy())
    elif name == _CONTROL:
        channels = ["b", "run"]
        wiring = dict(commands=["run"], states=["b"])
    else:
        wiring = dict(inputs=["a", "b"], output="span", operation="temperature_span",
                      when=[dict(channel="run", op="eq", value=1., unit="1")])
    return dict(component_id=name, channels=channels, relation_ids=[relation], sample_count=samples,
                wiring=wiring, status="ELIGIBLE")


def _plan(*rows):
    plan = dict(schema="phm.autogen.mechanism-selection.v1", task="classification",
                data_role="TRAIN", input_channels=_CHANNELS.copy(), candidates=list(rows),
                resource_limits=dict(max_parameters=3_000_000, max_latency_ms=100.0))
    return {**plan, "plan_sha256": digest(plan)}


def _names(model):
    return [b["component_id"] for b in model.topology["branches"]]


def test_graph_uses_owner_adjacency_and_control_uses_command_and_state_order():
    plan = _plan(_row(_GRAPH, "owner"), _row(_CONTROL, "cmd"))
    model = build_classifier(plan, classes=2, mean=_MEAN, scale=_SCALE)
    x = torch.randn(3, 8, 4)
    calls = {}
    for name, module in model.encoders.items():
        module.register_forward_pre_hook(lambda mod, args, key=name: calls.update({key: args}))
    model(x)
    z = (x - torch.tensor(_MEAN)) / torch.tensor(_SCALE)
    features, adjacency = calls[_GRAPH]
    torch.testing.assert_close(features, z[..., [3, 1, 2]].reshape(24, 3, 1))
    torch.testing.assert_close(adjacency, torch.ones(3, 3) - torch.eye(3))
    state, command = calls[_CONTROL]
    torch.testing.assert_close(state, z[..., [1]])
    torch.testing.assert_close(command, z[..., [0]])


def test_formula_only_reads_operands_in_raw_units_and_masks_before_pooling():
    plan = _plan(_row(_FORMULA))
    model = build_classifier(plan, classes=2, mean=_MEAN, scale=_SCALE)
    with torch.no_grad():
        model.head.weight.fill_(1.)
        model.head.bias.zero_()
    # Only the first step is applicable. Prediction is (20 - 10 - 4) / 2 = 3.
    x = torch.tensor([[[1., 10., 7., 20.], [0., 20., 100., 0.]]], requires_grad=True)
    logits = model(x)
    torch.testing.assert_close(logits, torch.full((1, 2), 1.5))
    logits[0, 0].backward()
    torch.testing.assert_close(x.grad, torch.tensor([[[0., -.25, 0., .25], [0., 0., 0., 0.]]]))


def test_residual_receives_the_actual_physics_prediction_and_masks_its_bias():
    model = build_classifier(_plan(_row(_RESIDUAL), _row(_FORMULA)), classes=2, hidden_size=2,
                             mean=_MEAN, scale=_SCALE)
    assert [_FORMULA, _RESIDUAL] in model.topology["edges"]
    # Disable the direct physical readout and keep only the residual branch.
    with torch.no_grad():
        for p in model.parameters():
            p.fill_(1.)
        model.head.weight[:, 0].zero_()
        model.head.bias.zero_()
    x = torch.tensor([[[1., 10., 10., 20.], [0., 1., 5., 9.]]], requires_grad=True)
    calls = []
    model.encoders[_RESIDUAL].register_forward_pre_hook(lambda mod, args: calls.append(args))
    y = model(x)
    obs, pred = calls[0]
    assert obs[0, 0, 0] == 3 and pred[0, 0, 0] == 3
    y.sum().backward()
    assert x.grad[0, 0, 3] != 0 and x.grad[0, 0, 2] != 0
    assert torch.count_nonzero(x.grad[0, 1]) == 0
    assert torch.equal(model(torch.zeros_like(x)), torch.zeros_like(y))


def test_training_and_strict_replay_of_wired_branches():
    plan = _plan(_row(_RESIDUAL), _row(_GRAPH, "owner"), _row(_FORMULA), _row(_CONTROL, "cmd"))
    model = build_classifier(plan, classes=3, mean=_MEAN, scale=_SCALE)
    assert set(_names(model)) == {_GRAPH, _CONTROL, _FORMULA, _RESIDUAL}
    x = torch.randn(3, 16, 4)
    x[:, ::2, 0] = 1.
    optimizer = torch.optim.Adam(model.parameters())
    torch.nn.functional.cross_entropy(model(x), torch.arange(3)).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    optimizer.step()
    stream = io.BytesIO()
    torch.save(model.state_dict(), stream)
    stream.seek(0)
    other = build_classifier(json.loads(json.dumps(plan)), classes=3)
    other.load_state_dict(torch.load(stream, weights_only=True), strict=True)
    assert other.topology == json.loads(json.dumps(model.topology))
    torch.testing.assert_close(model.eval()(x), other.eval()(x), atol=0, rtol=0)


def test_residual_loses_eligibility_if_its_own_physics_is_removed_or_changed():
    formula, residual = _row(_FORMULA), _row(_RESIDUAL)
    formula["status"] = "REFUSED"
    with pytest.raises(ValueError, match="PHYSICS"):
        build_classifier(_plan(formula, residual), classes=2)
    fallback = _row(_FORMULA, "unrelated")
    for different in ("relation", "formula"):
        if different == "formula":
            fallback["relation_ids"] = residual["relation_ids"]
            fallback["wiring"]["operation"] = "sum"
        model = build_classifier(_plan(formula, residual, fallback), classes=2)
        assert _names(model) == [_FORMULA]
        assert model.topology["excluded"][0]["component_id"] == _RESIDUAL


def test_formula_pair_selection_is_independent_of_row_order():
    rows = [_row(_FORMULA, "orphan", 1024), _row(_FORMULA, "weaker", 128),
            _row(_RESIDUAL, "weaker", 64), _row(_FORMULA, "best", 96),
            _row(_RESIDUAL, "best", 96)]
    for order in (rows, rows[::-1]):
        model = build_classifier(_plan(*order), classes=2)
        assert _names(model) == [_FORMULA, _RESIDUAL]
        assert all(b["relation_ids"] == ["best"] for b in model.topology["branches"])


@pytest.mark.parametrize("name,patch", [
    (_GRAPH, {"nodes": ["b", "a", "span"]}), (_GRAPH, {"owner": ""}),
    (_CONTROL, {"commands": ["b"]}), (_CONTROL, {"states": ["a", "b"]}),
    (_FORMULA, {"operation": "eval"}), (_FORMULA, {"output": "a"}),
    (_FORMULA, {"inputs": ["a", "span"]}), (_RESIDUAL, {"inputs": ["a"]}),
    (_FORMULA, {"when": [dict(channel="span", op="gt", value=1, unit="K")]}),
    (_FORMULA, {"when": [dict(channel="run", op="exec", value=1, unit="1")]}),
    (_FORMULA, {"when": [dict(channel="run", op="eq", value=True, unit="1")]}),
    (_FORMULA, {"when": []}), (_CONTROL, {"extra": "a"}),
])
def test_invalid_or_undeclared_wiring_is_rejected(name, patch):
    row = _row(name)
    row["wiring"].update(patch)
    with pytest.raises(ValueError, match="WIRING"):
        build_classifier(_plan(row), classes=2)


@pytest.mark.parametrize("field,value", [
    ("mean", [1., 2.]), ("mean", [1, 2, 3, float("inf")]),
    ("mean", [[1], [2], [3], [4]]), ("scale", [1., 1., 0., 1.]),
    ("scale", [True] * 4), ("scale", [-1.] * 4), ("scale", [1e-100] * 4),
])
def test_invalid_train_transform_is_rejected(field, value):
    with pytest.raises(ValueError, match="NORMALIZATION"):
        build_classifier(_plan(_row(_FORMULA)), classes=2, **{field: value})


def test_thermal_train_gradients_and_withdrawing_one_equation():
    import numpy as np

    from examples.mechanism.thermal_study import TRAIN_IDS, device, knowledge
    from phm_design.mechanism_selection import common_selection, select_components

    card = knowledge()
    ids = [c["id"] for c in card["channels"]]
    units = [c["unit"] for c in card["channels"]]
    groups = {g: device(g) for g in TRAIN_IDS}

    def select():
        plans = {}
        for group, (windows, _) in groups.items():
            segments = np.repeat(np.arange(len(windows)), windows.shape[1])
            sample = (ids, units, np.concatenate(windows), segments, len(segments), group)
            plans[group] = select_components(
                card, sample, task="classification", data_role="TRAIN",
                resource_limits={"max_parameters": 3_000_000, "max_latency_ms": 100.0})
        return common_selection(plans)

    baseline = select()
    # Keep the observations, units, arithmetic and all other relations fixed.
    card["evidence"].append(dict(id="unverified", kind="hypothesis", scope="PROPOSED",
                                 source="test", note="unreviewed temperature equation"))
    next(r for r in card["relations"] if r["id"] == "span")["evidence"] = ["unverified"]
    revised = select()
    assert baseline["group_train_sha256"] == revised["group_train_sha256"]
    assert baseline["card_sha256"] != revised["card_sha256"]
    x = torch.tensor(np.concatenate([w for w, _ in groups.values()]))
    transform = dict(mean=x.mean((0, 1)).tolist(), scale=x.std((0, 1)).tolist())
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(7)
        full = build_classifier(baseline, classes=2, **transform)
        reduced = build_classifier(revised, classes=2, **transform)
    assert set(_names(full)) == {_FORMULA, _RESIDUAL, _GRAPH, _CONTROL, "shared_group_encoder",
                                 "multiscale_temporal", "slow_dynamics_ssm", "transient_tcn"}
    assert set(_names(reduced)) == set(_names(full)) - {_FORMULA, _RESIDUAL}
    assert reduced(x).shape == (len(x), 2)
    # Each device must propagate gradients separately. A pooled sum could hide
    # a disconnected path for one device. The arithmetic block has no weights.
    for group, (windows, labels) in groups.items():
        full.zero_grad(set_to_none=True)
        logits = full(torch.tensor(windows))
        torch.nn.functional.cross_entropy(logits, torch.tensor(labels)).backward()
        for name, module in full.encoders.items():
            if name == _FORMULA:
                assert not list(module.parameters())
                continue
            gradients = [p.grad for p in module.parameters()]
            assert all(g is not None and torch.isfinite(g).all() for g in gradients), (group, name)
            assert any(torch.count_nonzero(g) for g in gradients), (group, name)
