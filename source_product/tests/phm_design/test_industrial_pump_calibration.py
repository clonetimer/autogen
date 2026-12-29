"""Synthetic pump cycles only. Nothing in the unit suite opens DOR's snapshots."""
from hashlib import sha256
import json

import pytest

from phm_design.industrial_contracts import ContractRejected
from scripts import evaluate_dor_pump as adapter


def _fixture(root, monkeypatch, *, cal_count=10, groups=2, sealed=None, changes=None):
    root.mkdir(exist_ok=True)
    cycles = [("train", "train_A", "0", n) for n in range(1, 7)]
    cycles += [("train", "train_B", "1", 17), ("train", "train_B", "2", 19)]
    cycles += [("cal", f"cal_{i % groups}", "0", 1.05 + i / 10)
               for i in range(cal_count)]
    # Non-healthy cal features and all unused evaluation values are invalid
    # numbers. Extracting either would fail the test.
    cycles.append(("cal", "cal_fault", "1", "protected"))
    for split, offset in (("val", 0), ("test", 1)):
        cycles.extend([(split, split + "_A", "0", 2.5 + offset),
                       (split, split + "_B", "1", 20 + offset),
                       (split, split + "_B", "2", 22 + offset)])
    lines = [",".join(("sample_id", "row_id", "split_group", "split", "fault_label",
                       *adapter.source.COLUMNS))]
    for i, (split, group, label, reading) in enumerate(cycles):
        if split == sealed:
            label = reading = "protected"
        lines.append(",".join([f"id{i}", str(i), group, split, label,
                               *([str(reading)] * len(adapter.source.COLUMNS))]))
    raw = "\n".join(lines)
    if changes:
        before, after = changes
        assert before in raw
        raw = raw.replace(before, after, 1)
    data = raw.encode()
    manifest = json.dumps({
        "dataset_id": "synthetic_pump", "supervision": {
            "normal_label": "0", "class_frame": ["0", "1", "2"]},
        "data": {"sha256": sha256(data).hexdigest(), "row_count": len(cycles)},
    }).encode()
    (root / "dataset_manifest.json").write_bytes(manifest)
    (root / "hydraulic_pump_features.csv").write_bytes(data)
    monkeypatch.setattr(adapter.source, "MANIFEST_SHA", sha256(manifest).hexdigest())


def test_identical_frozen_design_for_distinct_evaluation_splits(tmp_path, monkeypatch):
    _fixture(tmp_path, monkeypatch)
    val, test = [adapter.evaluate(tmp_path, split=s) for s in ("val", "test")]
    assert val["design_sha256"] == test["design_sha256"]
    assert val["design"] == test["design"]
    design = val["design"]
    assert design["train_count"] == 8 and design["healthy_train_count"] == 6
    assert design["healthy_cal_count"] == 10
    assert design["random_forest"]["options"] == {
        "n_estimators": 40, "random_state": 42, "n_jobs": 1}
    assert set(val["methods"]) == {
        "fixed_peak_z", "calibrated_peak_z", "calibrated_knn", "random_forest"}
    for report in val, test:
        assert not report["blind_evaluation"] and not report["production_qualified"]
        assert not report["cycle_independence_established"]
        assert report["split"] in ("val", "test")
        for method in report["methods"].values():
            metrics = method["overall"]
            assert method["status"] == "READY" and metrics["coverage"] == 1
            assert metrics["tp"] == 2 and metrics["tn"] == 1
            assert metrics["fp"] == 0 and metrics["fn"] == 0
            assert all(x["recall"] == 1 for x in metrics["by_fault_state"].values())
            healthy = method["by_group"][report["split"] + "_A"]
            assert healthy["fault_recall"] is None
            assert method["by_group"][report["split"] + "_B"]["false_alarm_fraction"] is None
        for name in ("peak_z", "knn"):
            assert design["cycle_cutoffs"][name]["n"] == 10
            assert design["group_max_cutoffs"][name]["n"] == 2
            entry = report["group_max_sensitivity"]["calibrated_" + name]
            assert entry["status"] == "ABSTAIN"
            metrics = entry["overall"]
            assert metrics["coverage"] == 0 and metrics["fault_recall"] is None
            assert metrics["unknown_fault"] == 2 and metrics["unknown_healthy"] == 1
            assert metrics["fn"] == metrics["tn"] == 0
        json.dumps(report, allow_nan=False)


@pytest.mark.parametrize(("score", "sealed"), [("val", "test"), ("test", "val")])
def test_unselected_split_labels_and_readings_are_never_extracted(
        tmp_path, monkeypatch, score, sealed):
    _fixture(tmp_path, monkeypatch, sealed=sealed)
    a = adapter.evaluate(tmp_path, split=score)
    with pytest.raises(ContractRejected, match="PUMP_UNKNOWN_LABEL"):
        adapter.evaluate(tmp_path, split=sealed)
    _fixture(tmp_path, monkeypatch)
    b = adapter.evaluate(tmp_path, split=score)
    assert a["csv_sha256"] != b["csv_sha256"]
    assert a["design_sha256"] == b["design_sha256"]
    assert a["methods"] == b["methods"]


def test_small_calibration_rejects_only_the_calibrated_arms(tmp_path, monkeypatch):
    _fixture(tmp_path, monkeypatch, cal_count=8)
    result = adapter.evaluate(tmp_path, split="val")
    for name in ("peak_z", "knn"):
        assert result["methods"]["calibrated_" + name]["status"] == "ABSTAIN"
    assert result["methods"]["fixed_peak_z"]["status"] == "READY"
    assert result["methods"]["random_forest"]["status"] == "READY"


def test_group_maximum_is_scored_when_enough_units_exist(tmp_path, monkeypatch):
    _fixture(tmp_path, monkeypatch, cal_count=18, groups=9)
    result = adapter.evaluate(tmp_path, split="val")
    for name in ("peak_z", "knn"):
        grouped = result["design"]["group_max_cutoffs"][name]
        assert grouped["n"] == 9 and grouped["status"] == "READY"
        assert result["group_max_sensitivity"]["calibrated_" + name]["overall"]["coverage"] == 1


@pytest.mark.parametrize(("old", "new", "reason"), [
    ("id1,1", "id0,1", "DUPLICATE_CYCLE"),
    ("val_A,val", "train_A,val", "GROUP_CROSSES_SPLITS"),
    ("test_A,test", "cal_0,test", "GROUP_CROSSES_SPLITS"),
    (",".join(["1.05"] * 6), ",".join(["1"] * 6), "TRAIN_FEATURES_REUSED"),
    (",".join(["2.5"] * 6), ",".join(["1.05"] * 6), "EVALUATION_REUSES"),
    (",".join(["2.5"] * 6), ",".join(["17"] * 6), "EVALUATION_REUSES"),
    ("cal_0,cal,0,1.05", "cal_0,cal,0,nan", "INVALID_SENSOR"),
])
def test_split_data_fences(tmp_path, monkeypatch, old, new, reason):
    _fixture(tmp_path, monkeypatch, changes=(old, new))
    with pytest.raises(ContractRejected, match=reason):
        adapter.evaluate(tmp_path, split="val")


def test_cli_determinism_and_nonoverwrite(tmp_path, monkeypatch):
    _fixture(tmp_path, monkeypatch)
    path = tmp_path / "result.json"
    command = ["--fixture", str(tmp_path), "--output", str(path), "--split", "test"]
    adapter.main(command)
    before = path.read_bytes()
    assert json.loads(before) == adapter.evaluate(tmp_path, split="test")
    with pytest.raises(SystemExit):
        adapter.main(command)
    assert path.read_bytes() == before
    with pytest.raises(ContractRejected, match="EXPECTED_VAL_OR_TEST"):
        adapter.evaluate(tmp_path, split="cal")
    with pytest.raises(ContractRejected, match="NO_HEALTHY_CALIBRATION"):
        _fixture(tmp_path, monkeypatch, cal_count=0)
        adapter.evaluate(tmp_path, split="test")
