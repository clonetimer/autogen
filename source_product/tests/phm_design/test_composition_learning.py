"""Numerical snapshots, transfer lineage, train-only scaling and component isolation."""
from copy import deepcopy
import json

import pytest

torch = pytest.importorskip("torch")

from phm_design.composition import learning as learn
from phm_design.composition.compiler import analyze, build
from phm_design.composition.protocol import default_components
from phm_design.io import digest


def _cards(layout="sequence", classes=2):
    inputs = {"layout": layout, "channels": [dict(
        name="reading", modality="sensor", unit="m", available_at_decision=True)]}
    if layout == "sequence":
        inputs.update(time_field="utc", window_samples=8)
        inputs["channels"][0]["sampling_hz"] = 8
    task = {"kind": "classification" if classes else "regression",
            "target": "quality", "definition": "当前观测", "label_source": "试验标签"}
    if classes:
        task["labels"] = [f"state{i}" for i in range(classes)]
    else:
        task["unit"] = "kg"
    metric = "macro_f1" if classes else "mae"
    if layout == "sequence" and classes == 2:
        metric = "worst_recall_specificity"
    return dict(
        data=dict(schema="phm.autogen.data.v1", project_id="study",
                  asset={"type_id": "equipment", "family": "custom"}, input=inputs,
                  data=dict(origin="synthetic", license="test", split="physical_group",
                            embargo_seconds=0)),
        task=dict(schema="phm.autogen.task.v1", task=task, objective={"metric": metric}),
        components=default_components(),
        strategy=dict(schema="phm.autogen.strategy.v1", mode="initial", optimizer="adam",
                      learning_rate=0.02, steps=4, max_candidates=8, max_nodes=32,
                      max_parameters=4096, max_macs=10**8, max_memory_mb=128,
                      max_fit_seconds=30, seed=2026, max_depth=4, allow_parallel=True))


def _graph(*names):
    return dict(schema="phm.autogen.network.v1", nodes=[
        {"id": f"n{i}", "inputs": [f"n{i-1}" if i else "input"], "component": name}
        for i, name in enumerate(names)], output=f"n{len(names)-1}")


def _samples(cards, group=0):
    inputs = cards["data"]["input"]
    labels = cards["task"]["task"].get("labels")
    rows, values = [], {}
    for i in range(6):
        rid = f"group{group}_{i}"
        label = labels[i % len(labels)] if labels else 45.0 + group + i
        rows.append(dict(role="TRAIN", physical_id=f"device{group}", record_id=rid, label=label))
        value = group * 4 + i
        values[rid] = ([[value + j / (i + 1)] for j in range(inputs["window_samples"])]
                       if inputs["layout"] == "sequence" else [value])
    return rows, values


def _transfer(cards, parent, trainable):
    child = deepcopy(cards)
    child["strategy"].update(mode="transfer", parent_sha256=parent["artifact_sha256"],
                             trainable=trainable, optimizer="sgd", seed=44)
    return child


def _resign(model):
    model["weights_sha256"] = digest(model["weights"])
    model["artifact_sha256"] = digest({k: v for k, v in model.items() if k != "artifact_sha256"})


@pytest.fixture(scope="module")
def parent():
    cards = _cards()
    spec = analyze(cards, _graph("conv", "attention", "mean", "dense", "head"))
    artifact, audit = learn.fit(cards, spec, *_samples(cards))
    assert audit["trainable_parameters"] == spec["parameters"]
    return cards, spec, artifact


@pytest.mark.parametrize("layout,classes", [
    ("tabular", 0), ("tabular", 3), ("sequence", 0), ("sequence", 2), ("sequence", 3),
])
def test_json_roundtrip_and_cpu_rng_isolation(layout, classes):
    cards = _cards(layout, classes)
    graph = (_graph("dense", "head") if layout == "tabular" else
             _graph("attention", "mean", "head"))
    spec = analyze(cards, graph)
    rows, values = _samples(cards)
    before = torch.get_rng_state().clone()
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
        a, audit = learn.fit(cards, spec, rows, values)
        restored = json.loads(json.dumps(a, allow_nan=False))
        learn.verify_artifact(cards, restored)
        preds = learn.predict(cards, restored, list(values.values()))
    assert a == restored
    assert torch.equal(torch.get_rng_state(), before)
    assert learn.fit(cards, spec, rows, values) == (a, audit)
    assert torch.equal(torch.get_rng_state(), before)
    assert len(preds) == len(rows)
    assert audit["scaler_source"] == "TRAIN"
    assert audit["train_records"] == len(rows)
    assert audit["estimated_bytes"] > spec["output_bytes"] * len(rows)
    if classes:
        assert set(preds) <= set(cards["task"]["task"]["labels"])
        assert audit["loss"] == "balanced_cross_entropy"
    else:
        assert audit["loss"] == "mae"
        assert a["scaler"]["target_center"] == pytest.approx(47.5)
        assert all(40.0 < v < 60.0 for v in preds)


def test_high_offset_normalization_and_fold_exclusion():
    cards = _cards("tabular", 0)
    spec = analyze(cards, _graph("head"))
    rows, values = _samples(cards)
    for value in values.values():
        value[0] += 1e11  # Would lose all variation if converted to FP32 before centering.
    a, _ = learn.fit(cards, spec, rows, values)
    assert a["scaler"]["center"] == [1e11 + 2.5]
    assert a["scaler"]["scale"] == pytest.approx([(35 / 12) ** 0.5])
    with pytest.raises(ValueError, match="TRAIN_BINDING"):
        learn.fit(cards, spec, rows, {**values, "held": [2.0]})
    for row in rows:
        row["label"] = 3.0
    a, _ = learn.fit(cards, spec, rows, values)
    assert a["scaler"]["target_scale"] > 0
    assert learn.predict(cards, a, list(values.values())) == pytest.approx([3.] * 6)


@pytest.mark.parametrize("mode,nodes", [
    ("all", ["n0", "n1", "n3", "n4"]), ("head", ["n4"]),
    (["n3", "n0"], ["n0", "n3"]), (["n1"], ["n1"]),
])
def test_instance_transfer_keeps_every_frozen_weight_and_eval_mode(parent, mode, nodes, monkeypatch):
    cards, spec, a = parent
    pristine = deepcopy(a)
    child = _transfer(cards, a, mode)
    observations = []
    original = learn._logits

    def trace(model, x, width):
        observations.append({k: op.training for k, op in model.operators.items()})
        return original(model, x, width)

    monkeypatch.setattr(learn, "_logits", trace)
    learn.verify_parent(child, a)
    b, evidence = learn.fit(child, spec, *_samples(child, 1), parent=a)
    learn.verify_artifact(child, b)
    assert evidence["trainable_nodes"] == nodes
    assert evidence["trainable_parameters"] == sum(n["parameters"] for n in spec["nodes"]
                                                   if n["id"] in nodes)
    assert evidence["scaler_source"] == "PARENT" and a["scaler"] == b["scaler"]
    assert b["devices"] == ["device0", "device1"]
    assert a == pristine
    owners = {op: n["id"] for n in spec["nodes"] for op in n["primitive_ids"]}
    assert observations[0] == {k: owner in nodes for k, owner in owners.items()}
    assert not any(observations[-1].values())
    changed = set()
    for name, before in a["weights"].items():
        instance = owners[name.split(".")[1]]
        if instance in nodes:
            assert name in evidence["trainable_names"]
            if before != b["weights"][name]:
                changed.add(instance)
        else:
            assert name in evidence["frozen_names"]
            assert b["weights"][name] == before
    assert changed == set(nodes)


@pytest.mark.parametrize("trainable", [["n2"], ["n25"], [], ["n0", "n0"], ["n1", "n2"]])
def test_unknown_empty_duplicate_or_stateless_selection_fails_before_fitting(parent, trainable):
    cards, spec, a = parent
    child = _transfer(cards, a, trainable)
    with pytest.raises(ValueError):
        learn.verify_parent(child, a)
    with pytest.raises(ValueError):
        learn.fit(child, spec, *_samples(child, 1), parent=a)


def test_head_selection_means_entire_declared_head_not_just_last_linear():
    cards = _cards("tabular", 3)
    head = next(item for item in cards["components"]["items"] if item["id"] == "head")
    head["nodes"] = [
        dict(op="linear", args={"width": 6}, inputs=["x0"]),
        dict(op="tanh", args={}, inputs=["n0"]),
        dict(op="linear", args={"width": "$outputs"}, inputs=["n1"]),
    ]
    spec = analyze(cards, _graph("dense", "head"))
    a, _ = learn.fit(cards, spec, *_samples(cards))
    child = _transfer(cards, a, "head")
    _, audit = learn.fit(child, spec, *_samples(cards, 1), parent=a)
    assert audit["trainable_names"] == sorted(build(child, spec["graph"]).head_parameter_names)
    assert len(audit["trainable_names"]) == 4


def test_ancestral_device_record_and_shifted_waveform_exclusion(parent):
    cards, spec, a = parent
    child = _transfer(cards, a, "head")
    b, _ = learn.fit(child, spec, *_samples(cards, 1), parent=a)
    grandchild = _transfer(child, b, "all")
    first, original = _samples(cards)
    for case in ("devices", "record_hashes", "wave_hashes"):
        rows, values = _samples(cards, 2)
        if case == "devices":
            rows[0]["physical_id"] = first[0]["physical_id"]
        elif case == "record_hashes":
            rid = first[0]["record_id"]
            values[rid] = values.pop(rows[0]["record_id"])
            rows[0]["record_id"] = rid
        else:
            values[rows[0]["record_id"]] = [[int(t[0])] for t in original[first[0]["record_id"]]]
        with pytest.raises(ValueError, match="REUSE_" + case.upper()):
            learn.verify_training_batch(grandchild, rows, values, parent=b)
        with pytest.raises(ValueError, match="REUSE_" + case.upper()):
            learn.fit(grandchild, spec, rows, values, parent=b)
    rows, values = _samples(cards, 2)
    for r in rows:
        r.update(role="VALIDATION")
        del r["label"]
    learn.verify_disjoint(b, rows, values)
    with pytest.raises(ValueError, match="TRAIN_ONLY"):
        learn.fit(grandchild, spec, rows, values, parent=b)


def test_transfer_requires_a_matching_parent_and_graph(parent):
    cards, spec, a = parent
    child = _transfer(cards, a, "head")
    rows, values = _samples(cards, 2)
    with pytest.raises(ValueError, match="UNEXPECTED_PARENT"):
        learn.fit(cards, spec, rows, values, parent=a)
    with pytest.raises(ValueError, match="PARENT_REQUIRED"):
        learn.fit(child, spec, rows, values)
    with pytest.raises(ValueError, match="TRANSFER_GRAPH_CHANGED"):
        learn.fit(child, analyze(child, _graph("mean", "head")), rows, values, parent=a)
    child["strategy"]["parent_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="PARENT_REQUIRED"):
        learn.verify_parent(child, a)


@pytest.mark.parametrize("section", ["task", "data", "components"])
def test_even_compatible_shapes_must_keep_original_meaning(parent, section):
    cards, _, a = parent
    child = _transfer(cards, a, "all")
    if section == "task":
        child["task"]["task"]["labels"].reverse()
    elif section == "data":
        child["data"]["input"]["channels"][0]["unit"] = "cm"
    else:
        child["components"]["items"][0]["id"] = "renamed"
    with pytest.raises(ValueError, match="INTERFACE_CHANGED"):
        learn.verify_parent(child, a)


@pytest.mark.parametrize("case", ["digest", "schema", "extra", "missing", "nonfinite", "bool",
                                  "shape", "scale", "history", "invalid_number", "strategy"])
def test_invalid_numeric_snapshot_rejected_even_after_rehash(parent, case):
    cards, _, a = parent
    bad = deepcopy(a)
    weights = bad["weights"]
    name = next(n for n in weights if n.endswith(".bias"))
    if case == "digest":
        bad["weights"][name][0] = 1.0
    elif case == "schema":
        bad["schema"] = "old"
    elif case == "extra":
        weights["extra"] = []
    elif case == "missing":
        del weights[name]
    elif case == "nonfinite":
        weights[name][0] = float("nan")
    elif case == "bool":
        weights[name][0] = False
    elif case == "shape":
        weights[name].pop()
    elif case == "scale":
        bad["scaler"]["scale"][0] = 0.
    elif case == "history":
        bad["devices"] = ["device0", "device0"]
    elif case == "invalid_number":
        weights[name][0] = 0.1  # Not an exact round trip of any FP32 model weight.
    else:
        bad["strategy"]["optimizer"] = "unknown"
    if case not in {"digest", "nonfinite"}:
        _resign(bad)
    with pytest.raises(ValueError):
        learn.predict(cards, bad, list(_samples(cards)[1].values()))


@pytest.mark.parametrize("case", ["role", "unknown", "missing_class", "bool", "nan", "ragged",
                                  "missing_id", "duplicated_id", "wrong_layout", "copied_wave"])
def test_reject_invalid_training_batches(parent, case):
    cards, _, _ = parent
    rows, values = _samples(cards)
    rid = rows[0]["record_id"]
    if case == "role":
        rows[0]["role"] = "VALIDATION"
    elif case == "unknown":
        rows[0]["label"] = "ghost"
    elif case == "missing_class":
        for row in rows:
            row["label"] = "state0"
    elif case == "missing_id":
        del values[rid]
    elif case == "duplicated_id":
        rows[0]["record_id"] = rows[1]["record_id"]
    elif case == "copied_wave":
        rows[1]["physical_id"] = "other"
        values[rid] = values[rows[1]["record_id"]]
    else:
        if case == "bool":
            values[rid][0][0] = False
        elif case == "nan":
            values[rid][0][0] = float("inf")
        elif case == "ragged":
            values[rid][0].append(2)
        else:
            values[rid] = [1.]
    with pytest.raises(ValueError):
        learn.verify_training_batch(cards, rows, values)


def test_budget_and_tampered_plan_cannot_start_optimization(monkeypatch):
    cards = _cards()
    cards["data"]["input"]["window_samples"] = 32
    cards["strategy"]["max_memory_mb"] = 1
    spec = analyze(cards, _graph("attention", "mean", "head"))
    monkeypatch.setattr(learn, "_optimize", lambda *args: pytest.fail("unexpected fit"))
    with pytest.raises(ValueError, match="MEMORY_ESTIMATE"):
        learn.fit(cards, spec, *_samples(cards))
    with pytest.raises(ValueError, match="SPEC_CHANGED"):
        learn.fit(cards, {**spec, "parameters": 1}, *_samples(cards))


def test_deadline_and_failed_attempts_restore_rng_state(monkeypatch):
    cards = _cards("tabular", 0)
    spec = analyze(cards, _graph("head"))
    state = torch.get_rng_state()
    monkeypatch.setattr(learn, "perf_counter", iter([0., 60.]).__next__)
    with pytest.raises(ValueError, match="FIT_SECONDS_EXCEEDED"):
        learn.fit(cards, spec, *_samples(cards))
    assert torch.equal(torch.get_rng_state(), state)


@pytest.mark.parametrize("unknown", [True, False])
def test_fit_rejects_unsupported_data_even_when_called_directly(unknown):
    cards = _cards()
    spec = analyze(cards, _graph("mean", "head"))
    if unknown:
        cards["data"]["data"]["origin"] = "unknown"
    else:
        cards["data"]["input"]["channels"][0]["sampling_hz"] = 1e-8
    with pytest.raises(ValueError, match="UNVERIFIED_ORIGIN|UNSUPPORTED_CLOCK"):
        learn.fit(cards, spec, *_samples(cards))


def test_train_digest_matches_study_regardless_of_record_order():
    from phm_design.composition.study import _evidence

    cards = _cards()
    spec = analyze(cards, _graph("conv", "mean", "head"))
    rows, values = _samples(cards)
    direct = learn.fit(cards, spec, rows, values)
    rev = learn.fit(cards, spec, rows[::-1], dict(reversed(values.items())))
    assert direct == rev
    assert direct[0]["train_sha256"] == _evidence(rows, values) == direct[1]["train_sha256"]


def test_default_dtype_must_not_silently_change_initial_weights_or_transfer(parent):
    cards, spec, a = parent
    child = _transfer(cards, a, "all")
    rows, values = _samples(cards, 1)
    expected = learn.fit(child, spec, rows, values, parent=a)
    preds = learn.predict(cards, a, list(values.values()))
    dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        with pytest.raises(ValueError, match="DEFAULT_DTYPE"):
            learn.fit(cards, spec, rows, values)
        assert learn.predict(cards, a, list(values.values())) == preds
        assert learn.fit(child, spec, rows, values, parent=a) == expected
        assert torch.get_default_dtype() == torch.float64
    finally:
        torch.set_default_dtype(dtype)
