"""Evidence boundaries and expected outcomes for the synthetic fleet fixtures."""
from collections import Counter
from datetime import timedelta
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

import pytest

from examples.industrial_phm.make_fleet import make_fleet
from phm_design.industrial import fit_project
from phm_design.industrial.telemetry import utc
from phm_design.industrial_contracts import ContractRejected, validate_dataset
from phm_design.industrial_contracts.json_io import read_json


@pytest.fixture(scope="module")
def fleet(tmp_path_factory):
    root = tmp_path_factory.mktemp("history") / "fleet"
    make_fleet(root)
    return root


def test_script_runs_from_an_unrelated_directory_without_overwriting(fleet, tmp_path):
    script = Path(__file__).resolve().parents[2] / "examples/industrial_phm/make_fleet.py"
    root = tmp_path / "second"
    subprocess.run([sys.executable, str(script), "--out", str(root)], cwd=tmp_path, check=True)
    for file in fleet.rglob("*"):
        if file.is_file():
            assert (root / file.relative_to(fleet)).read_bytes() == file.read_bytes()
    with pytest.raises(FileExistsError):
        make_fleet(root)
    assert read_json(root / "policy.json") == {
        "min_devices": 2, "min_recall": 0.8, "max_false_alarm": 0.2, "max_regression": 0.0,
    }


def test_fleet_preserves_history_and_uses_new_holdouts(fleet):
    history, prior_cal = [], []
    seen = {k: set() for k in ("physical_id", "record_id", "source_sha256")}
    for name, counts in (("base", (24, 40, 12)), ("next", (42, 80, 24)), ("bad", (69, 80, 24))):
        root = fleet / name
        for card in ("equipment.json", "trial.json", "monitor.json"):
            assert (root / card).read_bytes() == (fleet / "base" / card).read_bytes()
        source = read_json(root / "train.json")
        training = source["records"]
        cal = read_json(root / "calibration.json")["records"]
        audit = read_json(root / "audit.json")["records"]
        assert cal[:len(training)] == audit[:len(training)] == training
        calibration, held = cal[len(training):], audit[len(training):]
        assert (len(training), len(calibration), len(held)) == counts
        assert training[:len(history)] == history and calibration[:len(prior_cal)] == prior_cal
        records = cal + held
        validate_dataset({**source, "records": records}, read_json(root / "equipment.json"),
                         read_json(root / "trial.json"))
        assert len({r["source_sha256"] for r in records}) == len(records)
        for row in records:
            data = root / row["role"].lower() / (row["record_id"] + ".csv")
            assert sha256(data.read_bytes()).hexdigest() == row["source_sha256"]
        added = training[len(history):] + calibration[len(prior_cal):] + held
        for field, values in seen.items():
            assert values.isdisjoint(row[field] for row in added)
            values.update(row[field] for row in added)
        assert set(Counter(r["physical_id"] for r in calibration).values()) == {2}
        assert {r["label"] for r in calibration} == {"NORMAL"}
        if name != "base":
            assert Counter(r["environment_id"] for r in held) == {"rated": 12, "high_load": 12}
            assert len({r["physical_id"] for r in held}) == 4
        history, prior_cal = training, calibration


def test_service_is_future_data_on_a_training_device(fleet):
    root = fleet / "next"
    run = read_json(root / "run.json")
    obs = root / "observations.csv"
    truth = read_json(root / "event-truth.json")
    assert sha256(obs.read_bytes()).hexdigest() == run["source_sha256"] == truth["source_sha256"]
    windows = read_json(root / "train.json")["records"]
    same = [r for r in windows if r["physical_id"] == run["physical_id"]]
    assert len(same) == 6 and run["environment_id"] == "high_load"
    assert run["session_id"] not in {r["session_id"] for r in same}
    first = utc(obs.read_text(encoding="utf-8").splitlines()[1].split(",")[0])
    assert first - max(utc(r["end_utc"]) for r in same) >= timedelta(days=1)
    with pytest.raises(ContractRejected, match="TRAINING_DEVICE_REUSED"):
        fit_project(root).replay(run, obs)


@pytest.mark.parametrize("stage", ["base", "next", "bad"])
def test_good_updates_are_separable_and_bad_labels_degrade_rated_health(fleet, stage):
    root = fleet / stage
    fitted = fit_project(root)
    assert 0 < fitted.receipt["total_estimator_fit_calls"] <= 64
    for method in ("peak_z", "knn"):
        model = fitted.calibrate(read_json(root / "calibration.json"), root / "calibration",
                                 method=method)
        assert all(g["n"] == 20 for g in model.calibration_profile["groups"])
        scores = model.validate(read_json(root / "audit.json"), root / "validation")
        for group in scores["groups"]:
            health = group["single_window_health"]
            assert health["coverage"] == 1
            if stage == "bad" and group["environment_id"] == "rated":
                assert health["fn"] == 3
            else:
                for metric in (health, group["model"]):
                    assert metric["tp"] == metric["tn"] == 3
