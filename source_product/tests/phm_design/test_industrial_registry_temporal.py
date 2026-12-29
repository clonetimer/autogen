"""A second compressor needs its own baseline and a later audit on both assets."""
from hashlib import sha256
import json
from random import Random
from shutil import copyfile

import pytest

from examples.industrial_phm.make_example import make_example, utc, WINDOW
from phm_design.industrial.registry import ModelRegistry
from phm_design.industrial_contracts import ContractRejected
from phm_design.industrial_contracts.json_io import read_json


DAY = 86400
OLD, NEW = "compressor_1", "compressor_2"
# These permissive numerical limits exercise the lifecycle, not field performance.
# Presence of both labels and full coverage remain mandatory.
POLICY = dict(min_devices=1, min_recall=0., max_false_alarm=1., max_regression=1.)


def _write(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def _csv(path, asset, mode, start, levels):
    # Independent sample noise and a device-specific operating point.
    rng = Random(f"{asset}:{mode}:{start}")
    pressure, temp = (8, 70) if mode == "rated" else (3, 45)
    if asset == NEW:
        pressure, temp = pressure + .4, temp + 3
    lines = ["time_utc,pressure,oil_temperature"]
    for i, level in enumerate(levels):
        for j in range(WINDOW):
            p = pressure - .1 * level + rng.uniform(-.02, .02)
            t = temp + level + rng.uniform(-.15, .15)
            lines.append(f"{utc(start + i * WINDOW + j)},{p:.5f},{t:.5f}")
    data = ("\n".join(lines) + "\n").encode()
    path.write_bytes(data)
    return sha256(data).hexdigest()


def _incoming(base, path, *, old_start=3 * DAY):
    """New TRAIN on day 3, then healthy CAL, then independent day 4 sessions."""
    path.mkdir()
    copyfile(base / "equipment.json", path / "equipment.json")
    batch = {**read_json(base / "train.json"), "records": []}

    def record(asset, role, mode, start, level):
        rid = f"added_{len(batch['records'])}"
        folder = path / role.lower()
        folder.mkdir(exist_ok=True)
        digest = _csv(folder / (rid + ".csv"), asset, mode, start, [level])
        batch["records"].append(dict(record_id=rid, physical_id=asset, role=role,
                                     environment_id=mode, session_id="s_" + rid,
                                     start_utc=utc(start), end_utc=utc(start + WINDOW),
                                     source_sha256=digest,
                                     label="NORMAL" if level < 6 else "ANOMALY"))

    for offset, mode in ((0, "idle"), (600, "rated")):
        for i in range(12):
            record(NEW, "TRAIN", mode, 2 * DAY + offset + 20 * i, (i % 5 - 2) * .3)
        for i in range(10):
            record(NEW, "CALIBRATION", mode, 2 * DAY + 43200 + offset + 20 * i, (i % 5 - 2) * .5)
        for asset, start in ((NEW, 3 * DAY), (OLD, old_start)):
            for i, level in enumerate((0, .1, 7, 8)):
                record(asset, "VALIDATION", mode, start + offset + 20 * i, level)
    return batch


@pytest.fixture(scope="module")
def initial(tmp_path_factory):
    folder = tmp_path_factory.mktemp("temporal_registry")
    base = folder / "base"
    make_example(base, "compressor")
    db = folder / "initial.db"
    registry = ModelRegistry(db)
    first = registry.register(base, policy=POLICY, activate_if_passed=True)
    assert first["decision"] == "ACTIVE" and first["gate"]["passed"]
    assert first["training"]["devices"] == 1
    assert first["candidate"]["target"] == "future_same_device"
    assert first["health_design"]["status"] == "PRESET"
    assert first["diagnostic_fit_calls"] == 2
    return base, db, first["version"]


def _clone(db, target):
    # A completed transaction has closed this database. Each test gets a fresh
    # copy of the same initial state, with no concurrent writers or pending WAL.
    return ModelRegistry(copyfile(db, target))


def test_temporal_update_and_known_device_replay(initial, tmp_path):
    base, db, version = initial
    registry = _clone(db, tmp_path / "live.db")
    incoming = tmp_path / "incoming"
    batch = _incoming(base, incoming)
    _write(incoming / "increment.json", batch)
    run = dict(read_json(base / "run.json"), physical_id=NEW, session_id="after_update")
    csv = tmp_path / "future.csv"
    run["source_sha256"] = _csv(csv, NEW, "rated", 4 * DAY, [0, 7, 8, 0, 0])
    with pytest.raises(ContractRejected, match="UNKNOWN_TRAIN_DEVICE_OR_CONTEXT"):
        registry.replay(run, csv, embargo_seconds=3600)
    update = registry.update(incoming, expected_active=version, activate_if_passed=True)
    assert update["parent"] == version and update["decision"] == "ACTIVE"
    assert update["new_devices"] == [NEW]
    assert update["diagnostic_fit_calls"] == 4
    assert update["candidate"]["held_sha256"] == update["incumbent"]["held_sha256"]
    gate = update["gate"]
    assert gate["passed"] and gate["devices"] == 2
    assert len(gate["groups"]) == 4
    for name in ("model", "single_window_health"):
        assert gate["aggregate"][name]["basis"] == "SHARED_GROUPS_ONLY"
        assert gate["aggregate"][name]["delta"]["records"] == 8
        assert update["incumbent"]["aggregate"][name]["coverage"] == .5
        assert update["candidate"]["aggregate"][name]["coverage"] == 1
        for group in gate["groups"]:
            if group["physical_id"] == NEW:
                assert group[name]["basis"] == "COVERAGE_EXTENSION"
                assert group[name]["incumbent"]["coverage"] == 0
            else:
                assert group[name]["basis"] == "SAME_POPULATION"
    # Reopening the registry restores the selected version without validation
    # files or ground truth and protects the last audit, not merely TRAIN/CAL.
    live = ModelRegistry(registry.path)
    result = live.replay(run, csv, embargo_seconds=3600, expected_active=update["version"])
    assert result["scope"] == "KNOWN_DEVICE_FUTURE_ONLY"
    assert result["active_version"] == update["version"] and not result["independent_validation"]
    assert result["future_boundary"]["last_protected_end_utc"] == utc(3 * DAY + 668)
    assert all(row["model_prediction"] is not None and row["calibrated"]["status"] == "READY"
               for row in result["windows"])
    with pytest.raises(ContractRejected, match="INVALID_EMBARGO"):
        live.replay(run, csv, embargo_seconds=3599)
    run["source_sha256"] = _csv(csv, NEW, "rated", 3 * DAY + 3600, [0, 7, 8])
    with pytest.raises(ContractRejected, match="EMBARGO_OR_TIME_REWIND"):
        live.replay(run, csv, embargo_seconds=3600)


def test_changing_only_held_labels_changes_assessment_not_design(initial, tmp_path):
    base, db, _ = initial
    incoming = tmp_path / "incoming"
    batch = _incoming(base, incoming)
    _write(incoming / "increment.json", batch)
    original = _clone(db, tmp_path / "original.db").update(incoming)
    for row in batch["records"]:
        if row["role"] == "VALIDATION" and row["physical_id"] == NEW:
            row["label"] = "NORMAL" if row["label"] == "ANOMALY" else "ANOMALY"
    _write(incoming / "increment.json", batch)
    relabelled = _clone(db, tmp_path / "relabelled.db").update(incoming)
    assert original["selection_sha256"] == relabelled["selection_sha256"]
    assert original["calibration"] == relabelled["calibration"]
    assert original["candidate"]["held_sha256"] != relabelled["candidate"]["held_sha256"]
    assert (original["candidate"]["aggregate"]["single_window_health"]
            != relabelled["candidate"]["aggregate"]["single_window_health"])


@pytest.mark.parametrize(("change", "reason"), [
    ("old_record", "HISTORICAL_RECORD_REUSED"),
    ("rewind", "HISTORICAL_EMBARGO_OR_REWIND"),
    ("old_session", "HISTORICAL_SESSION_REUSED"),
    ("label_column", "CSV_HEADER_OR_TARGET_LEAK"),
    ("no_truth", "INTAKE_LABEL_REQUIRED"),
])
def test_invalid_temporal_increment_is_atomic(initial, tmp_path, change, reason):
    base, db, _ = initial
    registry = _clone(db, tmp_path / "live.db")
    before = registry.status()
    incoming = tmp_path / "incoming"
    # A 20:00 start on day 1 respects the base calibration embargo but
    # precedes the day 2 validation session already used by the first version.
    batch = _incoming(base, incoming, old_start=72000 if change == "rewind" else 3 * DAY)
    prior = read_json(base / "audit.json")["records"][-1]
    if change == "old_record":
        batch["records"].append(prior)
        name = prior["record_id"] + ".csv"
        copyfile(base / "validation" / name, incoming / "validation" / name)
    if change == "old_session":
        batch["records"][-1]["session_id"] = prior["session_id"]
    if change == "label_column":
        row = batch["records"][-1]
        csv = incoming / "validation" / (row["record_id"] + ".csv")
        raw = csv.read_bytes().replace(b"pressure,", b"pressure,label,")
        csv.write_bytes(raw)
        row["source_sha256"] = sha256(raw).hexdigest()
    if change == "no_truth":
        batch["records"][-1]["label"] = None
    _write(incoming / "increment.json", batch)
    with pytest.raises(ContractRejected, match=reason):
        registry.update(incoming, activate_if_passed=True)
    assert registry.status() == before


@pytest.mark.parametrize(("remove", "reason"), [
    ((OLD, "VALIDATION"), "compressor_1/idle/MISSING_VALIDATION_CONTEXT"),
    ((NEW, "CALIBRATION"), "compressor_2/idle/single_window_health/INCOMPLETE_COVERAGE"),
])
def test_fresh_validation_and_calibration_required_per_device_mode(initial, tmp_path, remove, reason):
    base, db, version = initial
    registry = _clone(db, tmp_path / "live.db")
    incoming = tmp_path / "incoming"
    batch = _incoming(base, incoming)
    batch["records"] = [r for r in batch["records"] if r["environment_id"] != "idle"
                        or (r["physical_id"], r["role"]) != remove]
    _write(incoming / "increment.json", batch)
    failed = registry.update(incoming, activate_if_passed=True)
    assert failed["decision"] == "REJECTED" and reason in failed["gate"]["reasons"]
    assert registry.status()["active"] == version
    with pytest.raises(ContractRejected, match="GATE_REJECTED"):
        registry.activate(failed["version"])
