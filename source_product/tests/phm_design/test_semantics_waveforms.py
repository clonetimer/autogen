"""Offline motor waveforms contain no diagnostic labels or online timing claims."""
from collections import defaultdict
import csv
from datetime import timedelta
from pathlib import Path
import subprocess
import sys

import pytest

from examples.semantics.waveforms import make_waveforms
from phm_design.composition.documents import load_file
from phm_design.industrial.telemetry import utc
from phm_design.semantics.intake import load_unlabeled


@pytest.fixture(scope="module")
def waveforms(tmp_path_factory):
    root = tmp_path_factory.mktemp("motor") / "case"
    make_waveforms(root)
    return root


def test_waveform_cli_is_reproducible_and_does_not_overwrite(waveforms, tmp_path):
    root = tmp_path / "second"
    subprocess.run([sys.executable, "-I", "-S", "-c",
                    "import runpy,sys;sys.path[:0]=['src','.'];"
                    "runpy.run_module('examples.semantics.waveforms',run_name='__main__');"
                    "assert 'torch' not in sys.modules", "--out", str(root)],
                   cwd=Path(__file__).resolve().parents[2], check=True)

    def contents(directory):
        return {p.relative_to(directory): p.read_bytes() for p in directory.rglob("*") if p.is_file()}

    assert contents(root) == contents(waveforms)
    with pytest.raises(FileExistsError):
        make_waveforms(root)
    assert contents(root) == contents(waveforms)


def test_waveform_tree_has_no_supervision_or_receipts(waveforms):
    expected = {
        "cards/data.json", "cards/components.json", "cards/strategy.json",
        "info/observations.json", "raw/unlabeled.csv",
        *(f"raw/signals/window_{n:04d}.csv" for n in range(1, 49)),
    }
    assert {p.relative_to(waveforms).as_posix() for p in waveforms.rglob("*") if p.is_file()} == expected
    with (waveforms / "raw/unlabeled.csv").open(encoding="utf-8", newline="") as table:
        assert next(csv.reader(table)) == [
            "record_id", "physical_id", "session_id", "environment_id", "start_utc", "end_utc"]
    obs = load_file(waveforms / "info/observations.json")
    assert obs["label"] is None and obs["sources"][0]["availability"] == "offline"
    assert all(b["max_delay_s"] is None and b["representation"] == "raw" for b in obs["bindings"])


def test_unlabeled_sessions_are_contiguous_and_aligned(waveforms):
    data = load_file(waveforms / "cards/data.json")
    obs = load_file(waveforms / "info/observations.json")
    rows, windows, audit = load_unlabeled(data, obs, waveforms / "raw")
    assert audit["role"] == "UNLABELED" and audit["devices"] == 3
    assert audit["receipts"] == 0 and not audit["deployment_timing_verified"]
    assert audit["label_source"] is None and not audit["reference_hashes"]
    assert len(windows) == len(rows) == 48
    assert all(r["role"] == "UNLABELED" and "label" not in r for r in rows)
    assert all(c["unit"] == "m/s^2" and c["sampling_hz"] == 512 for c in data["input"]["channels"])
    assert len({r["source_sha256"] for r in rows}) == 48
    groups = defaultdict(list)
    for row in rows:
        signal = windows[row["record_id"]]
        assert len(signal) == 128 and all(len(point) == 2 for point in signal)
        assert all(len(set(axis)) > 1 for axis in zip(*signal))
        groups[row["session_id"]].append(row)
    assert len(groups) == 6
    assert {(r["physical_id"], r["environment_id"]) for r in rows} == {
        (f"motor_{number:02d}", load) for number in (1, 2, 3) for load in ("load_A", "load_B")}
    for records in groups.values():
        assert len(records) == 8
        cursor = utc(records[0]["start_utc"])
        for row in records:
            assert utc(row["start_utc"]) == cursor
            cursor += timedelta(milliseconds=250)
            assert utc(row["end_utc"]) == cursor
