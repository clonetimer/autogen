"""Tabular component selection, independent of CSV intake and card adapters."""
import builtins
import json

import pytest

from phm_design.design_input import tabular
from phm_design.industrial_contracts import ContractRejected
from phm_design.industrial_contracts.contracts import _fingerprint


def _case(labels=("Normal", "Fault"), devices=3):
    task = {"kind": "classification", "target": "outcome", "labels": list(labels)}
    contract = {
        "task": task, "input": {"layout": "tabular", "channels": [
            {"name": "score", "available_at_decision": True}]},
        "data": {"split": "physical_group"}, "lifecycle": {"mode": "initial"},
        "objective": {"metric": "macro_f1"},
        "budget": {"max_trials": 3, "max_memory_mb": 16, "max_fit_seconds": 30, "seed": 5},
    }
    records, values = [], {}
    for d in range(devices):
        for i, label in enumerate(labels):
            rid = f"row{d}_{i}"
            records.append(dict(record_id=rid, physical_id=f"d{d}", role="TRAIN", label=label))
            values[rid] = [i]
    return contract, records, values


def test_plan_no_fit_or_ml_imports_and_scalar_bounds(monkeypatch):
    original = builtins.__import__

    def guarded(name, *args, **kwargs):
        assert name.split(".")[0] not in {"sklearn", "numpy", "torch", "threadpoolctl"}
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded)
    contract, records, values = _case()
    specs = tabular.table_plan(contract, records, values)
    assert [(s["transform"], s["head"], s["parameter_bound"]) for s in specs] == [
        ("identity", "RidgeClassifier", 2), ("standardize", "RidgeClassifier", 4),
        ("identity", "DecisionTreeClassifier", 44)]
    assert all(s["channels"] == ["score"] and s["input_shape"] == [1] and
               s["output_shape"] == [1] and s["estimated_tensor_bytes"] > 0 for s in specs)
    contract["budget"]["max_parameters"] = 2
    assert tabular.table_plan(contract, records, values) == specs[:1]
    contract["budget"]["max_parameters"] = 1
    with pytest.raises(ContractRejected, match="PARAMETER_OR_MEMORY"):
        tabular.table_plan(contract, records, values)


def test_grouped_binary_classification_repeatable_and_no_protected_features():
    contract, records, values = _case()
    fitted, study = tabular.design_table(contract, records, values)
    assert fitted.predict([[0.0], [1.0]]) == ["Normal", "Fault"]
    assert study["selection_scope"] == "TRAIN"
    assert study["selected_spec"]["id"] == "identity_RidgeClassifier"
    assert study["actual_fit_calls"] == 10
    assert study["refit"]["train_count"] == 6
    for item in study["candidates"]:
        assert item["worst_score"] == item["macro_score"] == 1
        for fold in item["folds"]:
            assert fold["physical_id"] not in fold["train_counts_by_device"]
            assert fold["train_count"] == 4 and fold["held_count"] == 2
            assert fold["per_class"]["Fault"] == {"tp": 1, "fp": 0, "fn": 0}
    assert study == tabular.design_table(contract, records[::-1], values)[1]
    assert study == json.loads(json.dumps(study, allow_nan=False))
    assert study.pop("selection_sha256") == _fingerprint(study)
    for bad in ([], [[0.0, 1.0]], [[True]], [[float("inf")]], [["1"]]):
        with pytest.raises(ContractRejected):
            fitted.predict(bad)


def test_multiclass_non_monotonic_labels_and_missing_class_on_one_device():
    contract, records, values = _case(("High", "Low", "Medium"))
    # The ridge fits miss the middle class here. Only the last device lacks Medium.
    del values[records.pop()["record_id"]]
    fitted, study = tabular.design_table(contract, records, values)
    assert study["selected_spec"]["head"] == "DecisionTreeClassifier"
    assert fitted.predict([[0], [1], [2]]) == ["High", "Low", "Medium"]
    tree = study["candidates"][2]
    assert tree["worst_score"] == 1 and tree["folds"][2]["scored_classes"] == 2
    del values[records.pop(5)["record_id"]]
    with pytest.raises(ContractRejected, match="TWO_DEVICES_PER_DECLARED_CLASS"):
        tabular.table_plan(contract, records, values)


def test_device_weighted_standardization_estimated_only_on_training_fold():
    contract, records, values = _case()
    # Device means are 1, 4, 100. The last one has an extra row.
    for record, v in zip(records, [0, 2, 3, 5, 99, 101], strict=True):
        values[record["record_id"]] = [v]
    records.append(dict(record_id="extra", physical_id="d2", role="TRAIN", label="Normal"))
    values["extra"] = [100]
    _, study = tabular.design_table(contract, records, values)
    scaled = study["candidates"][1]["folds"]
    assert [fold["mean"][0] for fold in scaled] == pytest.approx([52, 50.5, 2.5])
    assert scaled[2]["scale"][0] == pytest.approx((3.25)**0.5)


def test_regression_prioritizes_worst_device_before_unweighted_mean():
    contract, rows, values = _case(("X", "Y", "Z"), devices=4)
    contract["task"] = {"kind": "regression", "target": "health", "unit": "1"}
    contract["objective"] = {"metric": "mae"}
    for _ in range(2):
        del values[rows.pop()["record_id"]]
    for r, y in zip(rows, [1, -1, -3, 3, 1, -3, -3, 2, 3, 0], strict=True):
        r["label"] = y
    predictor, study = tabular.design_table(contract, rows, values)
    ridge, _, tree = study["candidates"]
    assert study["selected_spec"] == ridge["spec"]
    assert ridge["worst_score"] < tree["worst_score"]
    assert ridge["macro_score"] > tree["macro_score"]
    assert ridge["macro_score"] == pytest.approx(sum(
        f["absolute_error_sum"] / f["held_count"] for f in ridge["folds"]) / 4)
    assert all(type(x) is float for x in predictor.predict([[0.5], [1]]))
    rows[0]["label"] = float("nan")
    with pytest.raises(ContractRejected, match="NUMERIC_TARGET"):
        tabular.table_plan(contract, rows, values)


def test_fit_and_resource_limits(monkeypatch):
    contract, records, values = _case()
    contract["budget"]["max_trials"] = 1
    assert tabular.design_table(contract, records, values)[1]["actual_fit_calls"] == 4
    assert len(tabular.table_plan(*_case(devices=31))) == 2
    assert len(tabular.table_plan(*_case(devices=63))) == 1
    with pytest.raises(ContractRejected, match="NO_REFIT_BUDGET"):
        tabular.table_plan(*_case(devices=64))
    clock = iter([0.0, 31.0])
    monkeypatch.setattr(tabular, "perf_counter", lambda: next(clock))
    with pytest.raises(ContractRejected, match="FIT_SECONDS"):
        tabular.design_table(contract, records, values)
    contract["budget"]["max_memory_mb"] = 1
    contract["input"]["channels"] = [
        {"name": f"feature{i}", "available_at_decision": True} for i in range(128)]
    records = [dict(records[i % 6], record_id=f"r{i}") for i in range(200)]
    with pytest.raises(ContractRejected, match="PARAMETER_OR_MEMORY"):
        tabular.table_plan(contract, records, {r["record_id"]: [1] * 128 for r in records})


@pytest.mark.parametrize(("change", "reason"), [
    (lambda c, r, v: r[0].update(role="VALIDATION"), "TRAIN_ONLY"),
    (lambda c, r, v: v.update(hidden=[1]), "RECORD_BINDING"),
    (lambda c, r, v: v.update(row0_0=[float("nan")]), "FINITE_NUMERIC"),
    (lambda c, r, v: c["input"]["channels"][0].update(name="outcome"), "PROTECTED"),
    (lambda c, r, v: c["data"].update(split="temporal_forward"), "PHYSICAL_GROUP"),
    (lambda c, r, v: c["lifecycle"].update(mode="update"), "UPDATE_UNSUPPORTED"),
    (lambda c, r, v: c["task"].update(kind="forecasting"), "UNSUPPORTED_TASK"),
])
def test_fail_closed_before_fitting(change, reason):
    inputs = _case()
    change(*inputs)
    with pytest.raises(ContractRejected, match=reason):
        tabular.design_table(*inputs)
