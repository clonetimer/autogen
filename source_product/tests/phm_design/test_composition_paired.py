"""A single acquisition reused under two targets, with disjoint evaluation devices."""
from collections import Counter
import os
from pathlib import Path
import subprocess
import sys

import pytest

from examples.composition.paired import make_paired
from phm_design.composition import design, evaluate, read_cards, samples


@pytest.fixture(scope="module")
def paired(tmp_path_factory):
    root = tmp_path_factory.mktemp("composition") / "paired"
    make_paired(root)
    return root


def test_only_task_and_targets_change(paired):
    phase, mass = paired / "phase", paired / "mass"
    files = {p.relative_to(phase) for p in phase.rglob("*") if p.is_file()}
    assert files == {p.relative_to(mass) for p in mass.rglob("*") if p.is_file()}
    assert sum(f.parent.name == "signals" for f in files) == 84
    changed = {p.as_posix() for p in files if (phase / p).read_bytes() != (mass / p).read_bytes()}
    assert changed == {"cards/task.json", "samples/train.csv", "samples/validation.csv"}
    for file in ("train.csv", "validation.csv"):
        rows = [(p / "samples" / file).read_bytes().splitlines() for p in (phase, mass)]
        assert rows[0][0] == rows[1][0] and rows[0][0].endswith(b",target")
        for a, b in zip(rows[0][1:], rows[1][1:], strict=True):
            assert a.rsplit(b",", 1)[0] == b.rsplit(b",", 1)[0] and a != b


def test_labels_and_device_support(paired):
    devices = {}
    for role, size in (("TRAIN", 48), ("VALIDATION", 36)):
        (rows, x), (weights, y) = [
            samples(read_cards(paired / name / "cards"), paired / name / "samples", role)
            for name in ("phase", "mass")]
        assert x == y and len(rows) == len(weights) == size
        devices[role] = {r["physical_id"] for r in rows}
        assert len(devices[role]) == size // 12
        for device in devices[role]:
            counts = Counter(r["label"] for r in rows if r["physical_id"] == device)
            assert counts == {"EARLY": 4, "MIDDLE": 4, "LATE": 4}
        for a, b in zip(rows, weights, strict=True):
            assert a["record_id"] == b["record_id"] and b["label"] > 0
            window = x[a["record_id"]]
            assert len(window) == 16 and all(len(point) == 2 for point in window)
            peak = max(range(16), key=lambda i: window[i][0])
            assert a["label"] == ("EARLY" if peak < 5 else "MIDDLE" if peak < 10 else "LATE")
    assert devices["TRAIN"].isdisjoint(devices["VALIDATION"])


def test_generator_needs_no_third_party_packages_and_never_overwrites(paired, tmp_path):
    target = tmp_path / "copy"
    subprocess.run([sys.executable, "-S", "-m", "examples.composition.paired", "--out", str(target)],
                   cwd=Path(__file__).resolve().parents[2], env={**os.environ, "PYTHONPATH": "src"},
                   check=True)
    with pytest.raises(FileExistsError):
        make_paired(target)
    for p in paired.rglob("*"):
        if p.is_file():
            assert (target / p.relative_to(paired)).read_bytes() == p.read_bytes()


@pytest.mark.parametrize("name,width,metric", [("phase", 3, "macro_f1"), ("mass", 1, "mae")])
def test_shared_components_infer_correct_heads_and_score_new_devices(paired, name, width, metric):
    torch = pytest.importorskip("torch")
    path = paired / name
    cards = read_cards(path / "cards")
    training = samples(cards, path / "samples")
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        model, study = design(cards, *training)
        held = samples(cards, path / "samples", "VALIDATION")
        result = evaluate(cards, model, *held)
    finally:
        torch.set_num_threads(threads)
    assert study["actual_fit_calls"] == study["plan"]["planned_fit_calls"] == 25
    for spec in study["plan"]["candidates"]:
        assert spec["input_shape"] == ["B", 16, 2]
        assert spec["output_shape"] == ["B", width]
    assert result["metric"] == study["metric"] == metric
    assert result["held_records"] == 36 and result["held_devices"] == 3
    assert not result["used_for_selection"]
    assert result["candidate"]["artifact_sha256"] == model["artifact_sha256"]
    assert all(fold["held_count"] == 12 for fold in result["candidate"]["folds"])
