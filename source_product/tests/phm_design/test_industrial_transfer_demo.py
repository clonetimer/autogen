"""Physical separation, signal semantics and health controls for the pump demo."""
from collections import Counter, defaultdict
import csv
from pathlib import Path
from statistics import fmean, pstdev
import subprocess
import sys

import pytest

from examples.industrial_phm.make_transfer import make_transfer
from phm_design.industrial import evaluate_events, fit_project, write_increment
from phm_design.industrial.future import replay_future
from phm_design.industrial_contracts import ContractRejected
from phm_design.industrial_contracts.json_io import read_json


@pytest.fixture(scope="module")
def transfer(tmp_path_factory):
    path = tmp_path_factory.mktemp("synthetic") / "transfer"
    make_transfer(path)
    return path


def test_transfer_cli_is_reproducible_and_refuses_overwrite(transfer, tmp_path):
    script = Path(__file__).resolve().parents[2] / "examples/industrial_phm/make_transfer.py"
    copy = tmp_path / "second"
    subprocess.run([sys.executable, str(script), "--out", str(copy)], cwd=tmp_path, check=True)
    with pytest.raises(FileExistsError):
        make_transfer(copy)
    for path in transfer.rglob("*"):
        if path.is_file():
            assert path.read_bytes() == (copy / path.relative_to(transfer)).read_bytes()
    assert read_json(transfer / "policy.json") == {
        "min_devices": 2, "min_recall": 0.8, "max_false_alarm": 0.2, "max_regression": 0.0,
    }


def test_transfer_prefixes_few_shot_counts_and_fresh_holdouts(transfer, tmp_path):
    seen = {k: set() for k in ("physical_id", "source_sha256", "record_id")}
    prior, previous_train, previous_cal = None, [], []
    for name, devices, per_class in (("base", 4, 6), ("next", 3, 2), ("bad", 3, 6)):
        root = transfer / name
        train = read_json(root / "train.json")["records"]
        cal = read_json(root / "calibration.json")["records"][len(train):]
        held = read_json(root / "audit.json")["records"][len(train):]
        assert train[:len(previous_train)] == previous_train
        assert cal[:len(previous_cal)] == previous_cal
        new = train[len(previous_train):]
        mode = "rated" if name == "base" else "high_load"
        modes = {"rated", mode}
        assert {r["environment_id"] for r in new} == {mode}
        assert Counter(r["environment_id"] for r in cal) == {m: 40 for m in modes}
        assert Counter(r["environment_id"] for r in held) == {m: 24 for m in modes}
        assert set(Counter(r["physical_id"] for r in cal).values()) == {2}
        assert {r["label"] for r in cal} == {"NORMAL"}
        for rows, count, size in ((new, devices, per_class), (held, 2 * len(modes), 6)):
            labels = defaultdict(Counter)
            for row in rows:
                labels[row["physical_id"]][row["label"]] += 1
            assert len(labels) == count
            assert all(c == {"NORMAL": size, "VIBRATION_FAULT": size} for c in labels.values())
        for rows in (new, cal[len(previous_cal):], held):
            for field, old in seen.items():
                values = {r[field] for r in rows}
                assert old.isdisjoint(values)
                old.update(values)
        if prior:
            receipt = write_increment(prior, root, tmp_path / name)
            assert receipt["added_records"] == {
                "TRAIN": len(new), "CALIBRATION": len(cal) - len(previous_cal), "VALIDATION": 48,
            }
        prior, previous_train, previous_cal = root, train, cal


def test_temporal_structure_disambiguates_overlapping_amplitudes(transfer):
    # High-load normal and rated positive faults share RMS values. Frequency
    # separates them, and only the added bad TRAIN observations are inverted.
    root = transfer / "bad"
    amplitudes = defaultdict(set)
    for row in read_json(root / "audit.json")["records"]:
        path = root / row["role"].lower() / (row["record_id"] + ".csv")
        with path.open(encoding="utf-8") as stream:
            samples = [float(r["vibration"]) for r in csv.DictReader(stream)]
        assert len(samples) == 32 and abs(fmean(samples)) < 1e-8
        crossings = sum(a * b < 0 for a, b in zip(samples, samples[1:]))
        is_fault = crossings > 12
        corrupt = row["physical_id"].startswith("pump_wrong_")
        assert (row["label"] == "VIBRATION_FAULT") == (is_fault != corrupt)
        if row["role"] == "VALIDATION":
            amplitudes[row["environment_id"], is_fault].add(round(pstdev(samples), 4))
    assert amplitudes["rated", True] & amplitudes["high_load", False]
    assert amplitudes["high_load", True] & amplitudes["rated", False]


@pytest.mark.parametrize("name", ["base", "next", "bad"])
def test_bad_labels_degrade_only_high_load_health(transfer, name):
    root = transfer / name
    fitted = fit_project(root)
    for method in ("peak_z", "knn"):
        model = fitted.calibrate(read_json(root / "calibration.json"), root / "calibration",
                                 method=method)
        assert {g["n"] for g in model.calibration_profile["groups"]} == {20}
        scores = model.validate(read_json(root / "audit.json"), root / "validation")
        for group in scores["groups"]:
            health = group["single_window_health"]
            assert health["coverage"] == 1 and health["tn"] == 6
            degraded = name == "bad" and group["environment_id"] == "high_load"
            assert health["fn"] == (3 if degraded else 0)


def test_replay_is_a_known_device_session_with_separate_truth(transfer):
    root = transfer / "next"
    run, obs = read_json(root / "run.json"), root / "observations.csv"
    assert run["physical_id"] == "pump_add_1" and run["environment_id"] == "high_load"
    model = fit_project(root)
    with pytest.raises(ContractRejected, match="TRAINING_DEVICE_REUSED"):
        model.replay(run, obs)
    replay = replay_future(model, run, obs, embargo_seconds=86400)
    assert replay["independent_validation"] is False
    scores = evaluate_events(replay, read_json(root / "event-truth.json"))
    assert scores["detected_events"] == 1 and scores["false_alarms"] == 0
    assert scores["events"][0]["first_open_window"] == 7
