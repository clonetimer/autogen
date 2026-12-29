"""Batch intake is append-only and checks all roles before publishing."""
from hashlib import sha256
import json
import shutil

import pytest

from examples.industrial_phm.make_example import make_example, utc
from examples.industrial_phm.make_fleet import make_fleet
from phm_design.industrial.intake import compose_project, write_increment
from phm_design.industrial_contracts import ContractRejected
from phm_design.industrial_contracts.contracts import _fingerprint
from phm_design.industrial_contracts.json_io import read_json


def _write(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


def _single_device(tmp_path, case="pump"):
    old, incoming, output = (tmp_path / name for name in ("old", "delta", "out"))
    make_example(old, case)
    incoming.mkdir()
    shutil.copyfile(old / "equipment.json", incoming / "equipment.json")
    delta = read_json(old / "train.json")
    delta["records"] = []
    second = "motor_current" if case == "pump" else "oil_temperature"
    for role in ("TRAIN", "CALIBRATION", "VALIDATION"):
        (incoming / role.lower()).mkdir()
        for i in range(3):
            rid = f"{role}_{i}"
            device = "new_asset" if case == "compressor" else f"asset_{role}"
            start = 4000 * len(delta["records"]) + 3 * 86400
            raw = (f"time_utc,pressure,{second}\n" + "".join(
                f"{utc(start + j)},6,{i + j}\n" for j in range(8))).encode()
            (incoming / role.lower() / f"{rid}.csv").write_bytes(raw)
            delta["records"].append(dict(
                record_id=rid, role=role, label="NORMAL", physical_id=device,
                environment_id="rated", session_id=rid, source_sha256=sha256(raw).hexdigest(),
                start_utc=utc(start), end_utc=utc(start + 8)))
    _write(incoming / "increment.json", delta)
    return old, incoming, output


@pytest.mark.parametrize(("before", "after"), [("base", "next"), ("next", "bad")])
def test_fleet_round_trip_and_no_old_validation_dependency(tmp_path, before, after):
    fleet = tmp_path / "fleet"
    make_fleet(fleet)
    old, expanded, incoming, target = (fleet / n for n in (before, after, "delta", "target"))
    (old / "audit.json").unlink()
    shutil.rmtree(old / "validation")
    exported = write_increment(old, expanded, incoming)
    assert exported == compose_project(old, incoming, target)
    assert exported["model_fitted"] is False
    assert set(p.name for p in incoming.glob("*.json")) == {"equipment.json", "increment.json"}
    for card in ("equipment", "monitor", "trial", "train", "calibration", "audit"):
        path = card + ".json"
        assert read_json(target / path) == read_json(expanded / path)
    for role in ("train", "calibration", "validation"):
        files = list((target / role).glob("*.csv"))
        assert len(files) == exported["total_records"][role.upper()]
        assert len(list((incoming / role).glob("*.csv"))) == exported["added_records"][role.upper()]
        for path in files:
            assert path.read_bytes() == (expanded / role / path.name).read_bytes()


@pytest.mark.parametrize("case", ["pump", "compressor"])
def test_single_new_device_with_valid_role_separation(tmp_path, case):
    old, incoming, target = _single_device(tmp_path, case)
    result = compose_project(old, incoming, target)
    assert result["train_sha256"] == _fingerprint(read_json(target / "train.json"))
    assert result["increment_sha256"] == _fingerprint(read_json(incoming / "increment.json"))
    assert result["added_records"] == {"TRAIN": 3, "CALIBRATION": 3, "VALIDATION": 3}
    assert len(result["new_devices"]) == 1
    assert not (target / "run.json").exists()
    before = (target / "train.json").read_bytes()
    with pytest.raises(ContractRejected, match="OUTPUT_EXISTS"):
        compose_project(old, incoming, target)
    assert (target / "train.json").read_bytes() == before


def test_allow_no_new_calibration_if_previous_calibration_is_retained(tmp_path):
    old, incoming, target = _single_device(tmp_path)
    path = incoming / "increment.json"
    delta = read_json(path)
    delta["records"] = [r for r in delta["records"] if r["role"] != "CALIBRATION"]
    _write(path, delta)
    shutil.rmtree(incoming / "calibration")
    result = compose_project(old, incoming, target)
    assert result["added_records"]["CALIBRATION"] == 0
    assert result["total_records"]["CALIBRATION"] == 40


@pytest.mark.parametrize(("change", "match"), [
    (lambda d: d.update(license="other"), "DATASET_MISMATCH"),
    (lambda d: d.update(records={}), "DATASET_MISMATCH"),
    (lambda d: d["records"][1].update(physical_id="pump_1"), "NEW_DEVICE"),
    (lambda d: d["records"][0].update(role="FINAL"), "INVALID_ROLE"),
    (lambda d: d["records"][0].update(record_id="r000"), "DUPLICATE"),
    (lambda d: d["records"][0].update(record_id="../unsafe"), "INVALID_IDENTIFIER"),
    (lambda d: d.update(records=d["records"][3:]), "TRAIN_AND_VALIDATION"),
    (lambda d: d.update(records=d["records"][:-3]), "TRAIN_AND_VALIDATION"),
    (lambda d: d["records"][3].update(label="PUMP_LOAD"), "CONFIRMED_HEALTHY"),
    (lambda d: d["records"][-1].update(label=None), "LABEL_REQUIRED"),
    (lambda d: d["records"][-1].update(physical_id="asset_TRAIN"), "CROSSES_DATA_ROLES"),
    (lambda d: d["records"][-1].update(source_sha256="0" * 64), "CSV_SHA256_MISMATCH"),
    (lambda d: d["records"][1].update(start_utc=d["records"][0]["start_utc"]), "OVERLAPPING"),
])
def test_bad_increment_is_not_published(tmp_path, change, match):
    old, incoming, target = _single_device(tmp_path)
    path = incoming / "increment.json"
    delta = read_json(path)
    change(delta)
    _write(path, delta)
    with pytest.raises(ContractRejected, match=match):
        compose_project(old, incoming, target)
    assert set(tmp_path.iterdir()) == {old, incoming}


def test_reject_different_engineering_units(tmp_path):
    old, incoming, target = _single_device(tmp_path)
    path = incoming / "equipment.json"
    equipment = read_json(path)
    equipment["channels"][0]["unit"] = "Pa"
    _write(path, equipment)
    with pytest.raises(ContractRejected, match="EQUIPMENT_CHANGED"):
        compose_project(old, incoming, target)
    assert not target.exists()


def test_previous_calibration_has_to_match_training(tmp_path):
    old, incoming, target = _single_device(tmp_path)
    path = old / "calibration.json"
    data = read_json(path)
    data["records"][0]["label"] = "PUMP_LOAD"
    _write(path, data)
    with pytest.raises(ContractRejected, match="CALIBRATION_TRAIN_MISMATCH"):
        compose_project(old, incoming, target)


def test_temporal_embargo_applies_across_added_calibration(tmp_path):
    old, incoming, target = _single_device(tmp_path, "compressor")
    path = incoming / "increment.json"
    delta = read_json(path)
    # The first calibration window is 2,792 seconds after the last TRAIN end.
    delta["records"][3].update(start_utc=utc(3 * 86400 + 3 * 3600),
                                end_utc=utc(3 * 86400 + 3 * 3600 + 8))
    _write(path, delta)
    with pytest.raises(ContractRejected, match="INSUFFICIENT_TEMPORAL_EMBARGO"):
        compose_project(old, incoming, target)


def test_same_signal_reencoded_in_validation_is_rejected(tmp_path):
    old, incoming, target = _single_device(tmp_path)
    path = incoming / "increment.json"
    delta = read_json(path)
    source = read_json(old / "train.json")["records"][0]
    raw = (old / "train" / (source["record_id"] + ".csv")).read_bytes().replace(b"\n", b"\r\n")
    row = delta["records"][-1]
    row.update(source_sha256=sha256(raw).hexdigest(), start_utc=source["start_utc"],
               end_utc=source["end_utc"])
    (incoming / "validation" / (row["record_id"] + ".csv")).write_bytes(raw)
    _write(path, delta)
    with pytest.raises(ContractRejected, match="NORMALIZED_SIGNAL_CROSSES_ROLES"):
        compose_project(old, incoming, target)
    assert set(tmp_path.iterdir()) == {old, incoming}


def test_export_rejects_relabelled_training_history(tmp_path):
    fleet = tmp_path / "fleet"
    make_fleet(fleet)
    path = fleet / "next" / "train.json"
    data = read_json(path)
    data["records"][0]["label"] = "PUMP_LOAD"
    _write(path, data)
    with pytest.raises(ContractRejected, match="NOT_APPEND_ONLY"):
        write_increment(fleet / "base", fleet / "next", fleet / "delta")
    assert not (fleet / "delta").exists()
