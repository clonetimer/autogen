"""Device-held, interior-mask reconstruction has no supervised task or labels."""
from copy import deepcopy
import json
import math

import pytest

torch = pytest.importorskip("torch")
from phm_design.composition import default_components
from phm_design.io import digest
from phm_design.semantics.reconstruct import _features, _model, encode, reconstruct


def _inputs(t=16, count=2):
    data = dict(schema="phm.autogen.data.v1", project_id="no_labels",
                asset=dict(type_id="test", family="machinery"),
                input=dict(layout="sequence", time_field="utc", window_samples=t,
                           channels=[dict(name=f"s{i}", modality="sensor", unit="A", sampling_hz=16,
                                          available_at_decision=True) for i in range(count)]),
                data=dict(origin="synthetic", license="test", split="physical_group", embargo_seconds=0))
    st = dict(schema="phm.autogen.strategy.v1", mode="initial", optimizer="adam", learning_rate=0.03,
              steps=3, max_candidates=1, max_nodes=8, max_parameters=4096, max_macs=1_000_000,
              max_memory_mb=32, max_fit_seconds=60, seed=42, max_depth=2, allow_parallel=True)
    rows = [dict(physical_id=f"d{i%3}", record_id=f"r{i}", role="UNLABELED") for i in range(6)]
    x = {r["record_id"]: [[j*(c+1)+10*i for c in range(count)] for j in range(t)]
         for i, r in enumerate(rows)}
    return data, default_components(), st, rows, x


def test_deterministic_reference_reconstruction_and_numeric_replay():
    data, catalog, st, rows, values = _inputs()
    before = deepcopy((data, catalog, st, rows, values))
    rng, threads = torch.random.get_rng_state(), torch.get_num_threads()
    result = reconstruct(data, catalog, st, rows, values)
    assert (data, catalog, st, rows, values) == before
    assert result == reconstruct(data, catalog, st, rows[::-1], values)
    encoded = json.loads(json.dumps(result, allow_nan=False))
    report, snapshot = encoded["report"], encoded["snapshot"]
    assert report["scope"] == "UNLABELED_ONLY"
    assert not report["labels_used"] and not report["production_approved"]
    assert report["macro_mae"]["interpolation"] == pytest.approx(0)
    assert report["macro_mae"]["model"] > 0  # retain a losing result
    assert report["macro_mae"]["mean"] > 0
    assert report["artifact_sha256"] == snapshot["artifact_sha256"]
    assert len(report["folds"]) == report["devices"] == 3
    for fold in report["folds"]:
        assert fold["physical_id"] not in fold["train_devices"]
        assert fold["held_records"] == 2 and fold["masked_steps"] == 4
        assert fold["train_records"] == 4
        assert len(fold["by_channel"]) == 2
        assert fold["by_channel"][0]["mae"]["interpolation"] == pytest.approx(0)
    windows = list(values.values())
    z = encode(data, catalog, snapshot, windows)
    assert z == encode(data, catalog, result["snapshot"], windows)
    assert [len(z), len(z[0]), len(z[0][0])] == [6, 16, 12]
    assert torch.isfinite(torch.tensor(z)).all()
    assert torch.equal(rng, torch.random.get_rng_state())
    assert threads == torch.get_num_threads()


def test_holdout_values_cannot_affect_preprocessing_or_mask():
    args = _inputs()
    original = reconstruct(*args)
    args[-1]["r0"][5][0] += 10000
    changed = reconstruct(*args)
    a, b = [result["report"]["folds"][0] for result in (original, changed)]
    assert a["physical_id"] == b["physical_id"] == "d0"
    for k in ("scaler", "mask_sha256", "train_sha256"):
        assert a[k] == b[k]
    assert original["snapshot"]["scaler"] != changed["snapshot"]["scaler"]


def test_hidden_values_do_not_reach_encoder_in_either_direction():
    with torch.random.fork_rng(devices=[]):
        recipe = next(c for c in default_components()["items"] if c["id"] == "conv")
        model = _model(torch, recipe, 2)
        x = torch.randn((3, 8, 2))
        mask = torch.zeros((3, 8), dtype=torch.bool)
        mask[:, 3:5] = True
        a = _features(torch, model, x, mask)
        x[mask] += 300
        assert torch.equal(a, _features(torch, model, x, mask))


def test_minimum_window_constant_channel_and_sgd():
    args = _inputs(t=3, count=1)
    args[2]["optimizer"] = "sgd"
    for x in args[-1].values():
        x[:] = [[1], [1], [1]]
    report = reconstruct(*args)["report"]
    assert report["settings"]["mask_length"] == 1
    assert all(math.isfinite(v) for v in report["macro_mae"].values())


@pytest.mark.parametrize("alter,code", [
    (lambda a: a[3][1].update(role="VALIDATION"), "UNLABELED_ONLY"),
    (lambda a: a[3][0].update(label=None), "UNLABELED_ONLY"),
    (lambda a: a[3][0].update(target="normal"), "UNLABELED_ONLY"),
    (lambda a: [r.update(physical_id="d") for r in a[3]], "DEVICE"),
    (lambda a: a[4].update(r1=a[4]["r0"]), "DUPLICATE_WAVE"),
    (lambda a: a[2].update(max_parameters=1), "MODEL_BUDGET"),
    (lambda a: a[2].update(max_macs=1), "MODEL_BUDGET"),
    (lambda a: a[2].update(allow_parallel=False), "TWO_PATH"),
    (lambda a: a[1].update(items=a[1]["items"][:2]), "NEEDS_ADJACENT"),
    (lambda a: a[0]["input"]["channels"][1].update(sampling_hz=4), "SEQUENCE_REQUIRED"),
])
def test_refuse_unfit_sources_or_impossible_budgets(alter, code):
    args = _inputs()
    alter(args)
    with pytest.raises(ValueError, match=code):
        reconstruct(*args)


def test_snapshot_binding_and_invalid_weight_dimensions():
    args = _inputs()
    data, catalog = args[:2]
    snapshot = reconstruct(*args)["snapshot"]
    windows = list(args[-1].values())
    modified = deepcopy(data)
    modified["input"]["channels"].reverse()
    with pytest.raises(ValueError, match="INTERFACE"):
        encode(modified, catalog, snapshot, windows)
    snapshot["weights"]["decoder.bias"].pop()
    with pytest.raises(ValueError, match="DIGEST"):
        encode(data, catalog, snapshot, windows)
    snapshot.pop("artifact_sha256")
    snapshot["artifact_sha256"] = digest(snapshot)
    with pytest.raises(ValueError, match="WEIGHT_SHAPE"):
        encode(data, catalog, snapshot, windows)


def test_scope_and_work_limits_before_fit():
    args = _inputs(t=512)
    args[2]["max_memory_mb"] = 1
    with pytest.raises(ValueError, match="MEMORY_ESTIMATE"):
        reconstruct(*args)
    args = _inputs(t=2048)
    args[2].update(max_memory_mb=512, max_macs=1_000_000_000, steps=500)
    args[1]["items"][3]["nodes"][0]["args"]["width"] = 32
    with pytest.raises(ValueError, match="TOTAL_FORWARD_BUDGET"):
        reconstruct(*args)


def test_unlabeled_intake_without_implicit_split_reads(tmp_path):
    from examples.semantics.waveforms import make_waveforms
    from phm_design.semantics.intake import load_unlabeled
    root = tmp_path / "signal"
    make_waveforms(root)
    for filename in ("train.csv", "validation.csv", "validation.orders.csv"):
        (root / "raw" / filename).write_text("invalid,invalid\n")
    obs = json.loads((root / "info/observations.json").read_bytes())
    data, catalog, strategy = [json.loads((root / "cards" / (kind + ".json")).read_bytes())
                               for kind in ("data", "components", "strategy")]
    rows, values, audit = load_unlabeled(data, obs, root / "raw")
    strategy["steps"] = 2
    result = reconstruct(data, catalog, strategy, rows, values)
    report = result["report"]
    assert report["records"] == audit["records"] == 48
    assert report["devices"] == audit["devices"] == 3
    assert report["settings"]["representation"] == ["B", 128, 12]
    assert report["settings"]["parameters"] == 86
