"""The downloadable examples are valid, reproducible inputs, including the update."""
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys

import pytest

from examples.design_input.make_bundles import make_bundles
from examples.industrial_phm.make_adaptation import make_adaptation
from phm_design.design_input.catalog import validate_contract
from phm_design.design_input.samples import read_split


@pytest.fixture(scope="module")
def bundles(tmp_path_factory):
    root = tmp_path_factory.mktemp("examples") / "bundles"
    make_bundles(root)
    return root


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _train(root):
    return read_split(root, _read(root / "contract.json"), "TRAIN")


def test_standalone_examples_are_reproducible_and_do_not_overwrite(bundles, tmp_path):
    script = Path(__file__).resolve().parents[2] / "examples/design_input/make_bundles.py"
    replica = tmp_path / "second"
    # Explicitly exclude installed packages. A new user can generate templates before
    # installing any numerical dependencies.
    subprocess.run([sys.executable, "-I", "-S", str(script), "--out", str(replica)],
                   cwd=tmp_path, check=True)
    with pytest.raises(FileExistsError):
        make_bundles(replica)

    def files(root):
        return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}

    assert files(replica) == files(bundles)
    assert {p.name for p in bundles.iterdir()} == {
        "pump", "pump-update", "furnace", "quality", "sorting", "life",
    }
    for root in bundles.iterdir():
        contract = _read(root / "contract.json")
        assert validate_contract(contract) == []
        assert contract["data"]["origin"] == "synthetic"
        assert contract["data"]["split"] == "physical_group"


def test_pump_batch_preserves_v5_metadata_waveforms_and_label_isolation(bundles, tmp_path):
    source = tmp_path / "original"
    make_adaptation(source)
    base = _read(bundles / "pump/contract.json")
    update = _read(bundles / "pump-update/contract.json")
    assert base["lifecycle"] == {"mode": "initial"}
    assert update["lifecycle"] == {
        "mode": "update", "parent_version": "0" * 64, "trigger": "new_devices",
        "use_unlabeled": True,
    }
    assert update == {**base, "lifecycle": update["lifecycle"]}
    assert base["asset"]["type_id"] == _read(source / "base/equipment.json")["equipment_id"]

    counts = {"TRAIN": (48, 12), "CALIBRATION": (40, 40), "VALIDATION": (36, 72)}
    for role, manifest in (("TRAIN", "train"), ("CALIBRATION", "calibration"),
                           ("VALIDATION", "audit")):
        initial, _ = read_split(bundles / "pump", base, role)
        increment, _ = read_split(bundles / "pump-update", update, role)
        assert (len(initial), len(increment)) == counts[role]
        # read_split regenerates each digest from the actual bytes on disk.
        for phase, records in (("base", initial), ("next", increment)):
            expected = _read(source / phase / f"{manifest}.json")["records"]
            if phase == "next" and role != "VALIDATION":
                records = initial + increment
            assert records == [r for r in expected if r["role"] == role]
    optional, _ = read_split(bundles / "pump-update", update, "UNLABELED")
    assert optional == _read(source / "next-unlabeled/unlabeled.json")["records"]
    assert len(optional) == 48 and all("label" not in row for row in optional)
    assert {r["physical_id"] for r in optional} == {"adapt_05", "adapt_06", "adapt_07"}
    assert not (bundles / "pump/unlabeled.csv").exists()


def test_furnace_has_only_healthy_two_channel_windows(bundles):
    records, values = _train(bundles / "furnace")
    assert set(Counter(r["physical_id"] for r in records).values()) == {10}
    assert {r["label"] for r in records} == {"NORMAL"}
    assert len(values) == 40
    assert all(len(points) == 16 and all(len(row) == 2 for row in points)
               for points in values.values())


def test_tables_support_device_holdout_and_explicit_censoring(bundles):
    parts, features = _train(bundles / "quality")
    assert len({r["physical_id"] for r in parts}) == 4
    assert len({r["label"] for r in parts}) > 50
    assert all(len(x) == 3 for x in features.values())

    cycles, features = _train(bundles / "sorting")
    devices = {r["physical_id"] for r in cycles}
    assert len(devices) == 4
    for device in devices:
        labels = Counter(r["label"] for r in cycles if r["physical_id"] == device)
        assert labels == {"NORMAL": 5, "SLIP": 5, "JAM": 5}
    assert all(len(x) == 2 for x in features.values())

    bearings, features = _train(bundles / "life")
    assert len(bearings) == len({r["physical_id"] for r in bearings}) == 8
    assert {r["event_observed"] for r in bearings} == {0, 1}
    assert all(r["label"] > 0 for r in bearings)
    assert all(len(x) == 2 for x in features.values())
