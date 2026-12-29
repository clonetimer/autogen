"""Synthetic gain transfer has fixed labels, device roles and isolated sidecars."""
from collections import Counter
import csv
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

import pytest

from examples.industrial_phm.make_adaptation import make_adaptation
from phm_design.industrial import write_increment
from phm_design.industrial.telemetry import load_records
from phm_design.industrial_contracts.json_io import read_json


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    root = tmp_path_factory.mktemp("adaptation") / "data"
    make_adaptation(root)
    return root


def test_compatible_with_existing_intake_and_unused_validation_assets(data, tmp_path):
    previous, seen = None, set()
    for name, n_train, n_cal in (("base", 48, 40), ("next", 12, 40), ("bad", 36, 0)):
        current = data / name
        train = read_json(current / "train.json")["records"]
        held = read_json(current / "audit.json")["records"][len(train):]
        calib = read_json(current / "calibration.json")["records"][len(train):]
        mode_counts = Counter({"rated": 36})
        if previous is not None:
            mode_counts.update({"high_load": 36})
            receipt = write_increment(previous, current, tmp_path / name)
            assert receipt["added_records"] == {
                "TRAIN": n_train, "CALIBRATION": n_cal, "VALIDATION": 72,
            }
        assert Counter(r["environment_id"] for r in held) == mode_counts
        assert set(Counter(r["physical_id"] for r in held).values()) == {12}
        assert set(Counter((r["physical_id"], r["label"]) for r in held).values()) == {6}
        assert {r["label"] for r in calib} == {"NORMAL"}
        for batch in (train[-n_train:], calib[-n_cal:] if n_cal else [], held):
            ids = {r["physical_id"] for r in batch}
            assert seen.isdisjoint(ids)
            seen.update(ids)
        previous = current


@pytest.mark.parametrize("name,count", [("next", 12), ("bad", 36)])
def test_unlabeled_manifest_follows_physical_groups_and_precedes_supervision(data, name, count):
    folder, project = data / (name + "-unlabeled"), data / name
    sidecar = read_json(folder / "unlabeled.json")
    assert set(sidecar) == {"schema", "equipment_id", "records"}
    assert sidecar["schema"] == "phm.autogen.unlabeled.v1"
    assert sidecar["equipment_id"] == read_json(project / "equipment.json")["equipment_id"]
    rows = sidecar["records"]
    assert len(rows) == 48
    assert all(set(row) == {"record_id", "physical_id", "environment_id", "session_id",
                            "start_utc", "end_utc", "source_sha256"} for row in rows)
    assert {r["environment_id"] for r in rows} == {"high_load"}
    labeled = read_json(project / "train.json")["records"][-count:]
    devices = {r["physical_id"] for r in labeled}
    assert Counter(r["physical_id"] for r in rows) == {asset: 16 for asset in devices}
    assert max(r["end_utc"] for r in rows) < min(r["start_utc"] for r in labeled)
    reserved = [r for file in ("calibration", "audit")
                for r in read_json(project / (file + ".json"))["records"]]
    for field in ("session_id", "record_id", "source_sha256"):
        assert {r[field] for r in rows}.isdisjoint(r[field] for r in reserved)

    windows = load_records(folder / "unlabeled", rows, channels=["vibration"], hz=32,
                           time_field="time_utc", policy=read_json(project / "monitor.json"))
    assert len(windows) == 48
    # Health and fault harmonics are both present, with no ground truth in the sidecar.
    for asset in devices:
        waves = [[sample[0] for sample in windows[r["record_id"]].values]
                 for r in rows if r["physical_id"] == asset]
        assert sum(sum(x * y < 0 for x, y in zip(wave, wave[1:])) > 12 for wave in waves) == 8


def _waveform(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return [float(row["vibration"]) for row in csv.DictReader(stream)]


def test_gain_only_changes_target_amplitude_across_all_roles_and_future(data, tmp_path):
    script = Path(__file__).resolve().parents[2] / "examples/industrial_phm/make_adaptation.py"
    unit = tmp_path / "unit"
    subprocess.run([sys.executable, str(script), "--out", str(unit), "--gain", "1"],
                   cwd=tmp_path, check=True)
    for name in ("base", "next", "bad"):
        project = data / name
        paths = [("observations.csv", read_json(project / "run.json"))]
        for card in ("calibration", "audit"):
            for r in read_json(project / (card + ".json"))["records"]:
                if card == "audit" and r["role"] == "TRAIN":
                    continue
                paths.append((r["role"].lower() + "/" + r["record_id"] + ".csv", r))
        if name != "base":
            sidecar = name + "-unlabeled"
            for r in read_json(data / sidecar / "unlabeled.json")["records"]:
                paths.append((f"../{sidecar}/unlabeled/{r['record_id']}.csv", r))
        for path, row in paths:
            measured, original = project / path, unit / name / path
            assert sha256(measured.read_bytes()).hexdigest() == row["source_sha256"]
            if row["environment_id"] == "rated":
                assert measured.read_bytes() == original.read_bytes()
            else:
                assert _waveform(measured) == pytest.approx([x / 2 for x in _waveform(original)])
        assert read_json(project / "event-truth.json")["source_sha256"] == paths[0][1]["source_sha256"]


def test_no_overwrite_and_invalid_gain_before_creating_files(data, tmp_path):
    with pytest.raises(FileExistsError):
        make_adaptation(data)
    for gain in (True, 0., -1., float("nan"), float("inf")):
        with pytest.raises(ValueError):
            make_adaptation(tmp_path / "invalid", gain=gain)
        assert not (tmp_path / "invalid").exists()


def test_only_adverse_training_increment_inverts_spectral_classes(data):
    root = data / "bad"
    train = read_json(root / "train.json")["records"]
    cutoff = len(read_json(data / "next/train.json")["records"])
    assert len(train) - cutoff == 36
    for index, row in enumerate(train):
        values = _waveform(root / "train" / (row["record_id"] + ".csv"))
        high_frequency = sum(a * b < 0 for a, b in zip(values, values[1:])) > 12
        assert (row["label"] != "NORMAL") == (high_frequency != (index >= cutoff))
