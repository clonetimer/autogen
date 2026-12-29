"""Synthetic partitions test the adapter, never claim real pump scores."""
from __future__ import annotations

from hashlib import sha256
import json

import pytest

from phm_design.industrial_contracts import ContractRejected
from scripts import replay_dor_pump as pump


def _fixture(tmp_path, monkeypatch, *, replace=None):
    # Protected labels, readings and non-reference train readings must not
    # be parsed by the scorer. Deliberately invalid numbers reveal any use.
    rows = [
        ("train", "A", "0", "1"), ("train", "A", "0", "2"),
        ("train", "A", "0", "3"), ("train", "A", "1", "sealed"),
        ("cal", "B", "sealed", "sealed"), ("test", "C", "sealed", "sealed"),
        ("val", "D", "0", "2.5"), ("val", "D", "2", "20"),
        ("val", "D", "1", "4"),
    ]
    header = ["sample_id", "row_id", "split_group", "split", "fault_label", *pump.COLUMNS]
    lines = [",".join(header)]
    for i, (split, group, label, value) in enumerate(rows):
        fields = [f"sample_{i}", str(i), group, split, label, *([value] * len(pump.COLUMNS))]
        lines.append(",".join(fields))
    csv_data = "\n".join(lines)
    if replace:
        assert replace[0] in csv_data
        csv_data = csv_data.replace(*replace, 1)
    raw = csv_data.encode()
    (tmp_path / "hydraulic_pump_features.csv").write_bytes(raw)
    manifest = json.dumps({
        "dataset_id": "fixture", "supervision": {"normal_label": "0", "class_frame": ["0", "1", "2"]},
        "data": {"sha256": sha256(raw).hexdigest(), "row_count": len(rows)},
    }).encode()
    (tmp_path / "dataset_manifest.json").write_bytes(manifest)
    monkeypatch.setattr(pump, "MANIFEST_SHA", sha256(manifest).hexdigest())


def test_health_replay_uses_only_train_normal_and_scores_only_val(tmp_path, monkeypatch):
    _fixture(tmp_path, monkeypatch)
    result = pump.replay(tmp_path)
    assert result["reference"]["cycles"] == 3
    assert result["validation"] == {
        "split": "val", "tp": 1, "fp": 0, "fn": 1, "tn": 1,
        "fault_recall": .5, "false_alarm_fraction": 0.,
    }
    assert not result["production_qualified"]
    assert "exploratory_supervised" not in result
    assert set(result["columns"]) == {
        "PS1__mean", "PS2__mean", "FS1__mean", "FS2__mean", "EPS1__mean", "VS1__rms",
    }
    path = tmp_path / "report.json"
    args = ["--fixture", str(tmp_path), "--output", str(path)]
    pump.main(args)
    assert json.loads(path.read_text(encoding="utf-8")) == result
    with pytest.raises(SystemExit):
        pump.main(args)


def test_supervised_comparison_is_post_hoc_and_preserves_health(tmp_path, monkeypatch):
    _fixture(tmp_path, monkeypatch, replace=(
        "1,sealed,sealed,sealed,sealed,sealed,sealed", "1,23,23,23,23,23,23"))
    baseline = pump.replay(tmp_path)
    output = tmp_path / "both.json"
    pump.main(["--fixture", str(tmp_path), "--compare-supervised", "--output", str(output)])
    report = json.loads(output.read_text(encoding="utf-8"))
    rf = report.pop("exploratory_supervised")
    assert report == baseline
    assert not rf["blind_evaluation"] and not rf["r96_search_used"]
    assert rf["training"] == {"split": "train", "cycles": 4, "faults": 1}
    assert rf["options"] == {"n_estimators": 40, "random_state": 42, "n_jobs": 1}
    assert rf["validation"]["tp"] + rf["validation"]["fn"] == 2
    assert rf["validation"]["fp"] + rf["validation"]["tn"] == 1


def test_supervised_rejects_missing_train_fault_features(tmp_path, monkeypatch):
    _fixture(tmp_path, monkeypatch)
    with pytest.raises(ContractRejected, match="INVALID_SENSOR"):
        pump.replay(tmp_path, compare_supervised=True)


@pytest.mark.parametrize("name", ["dataset_manifest.json", "hydraulic_pump_features.csv"])
def test_replay_requires_exact_bytes(name, tmp_path, monkeypatch):
    _fixture(tmp_path, monkeypatch)
    path = tmp_path / name
    path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ContractRejected, match="SHA256_MISMATCH"):
        pump.replay(tmp_path)


@pytest.mark.parametrize(("replace", "reason"), [
    (("D,val", "A,val"), "GROUP_CROSSES_SPLITS"),
    (("sample_8", "sample_7"), "DUPLICATE_CYCLE"),
    (("PS1__mean", "pump"), "COLUMNS_INVALID"),
    (("val,1,4", "val,1,nan"), "INVALID_SENSOR"),
    (("val,2,", "val,9,"), "UNKNOWN_LABEL"),
    (("2.5,2.5,2.5,2.5,2.5,2.5", "2,2,2,2,2,2"), "TRAIN_FEATURES_REUSED"),
])
def test_replay_rejects_leaky_or_invalid_rows(tmp_path, monkeypatch, replace, reason):
    _fixture(tmp_path, monkeypatch, replace=replace)
    with pytest.raises(ContractRejected, match=reason):
        pump.replay(tmp_path)
