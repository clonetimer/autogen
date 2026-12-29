"""Synthetic calibration units and event metadata are separate from replay."""
from collections import Counter, defaultdict
from hashlib import sha256

import pytest

from examples.industrial_phm.make_example import make_example
from phm_design.industrial_contracts import validate_dataset
from phm_design.industrial_contracts.json_io import read_json


@pytest.mark.parametrize("case", ["pump", "compressor"])
def test_independent_calibration_units_and_event_truth(case, tmp_path):
    project = tmp_path / case
    make_example(project, case)
    train, audit, calibration, run, truth, equipment, trial = (
        read_json(project / f"{name}.json")
        for name in ("train", "audit", "calibration", "run", "event-truth",
                     "equipment", "trial")
    )
    n = len(train["records"])
    assert n == 24
    assert {**calibration, "records": calibration["records"][:n]} == train
    assert audit["records"][:n] == train["records"]
    held = audit["records"][n:]
    cal = calibration["records"][n:]
    assert len(held) == 12 and all(r["role"] == "VALIDATION" for r in held)
    joined = {**calibration, "records": calibration["records"] + held}
    validate_dataset(joined, equipment, trial)
    assert len({r["source_sha256"] for r in joined["records"]}) == len(joined["records"])
    groups = defaultdict(Counter)
    for r in cal:
        assert r["role"] == "CALIBRATION" and r["label"] == trial["healthy_label"]
        group = r["physical_id" if case == "pump" else "session_id"]
        groups[r["environment_id"]][group] += 1
        path = project / "calibration" / (r["record_id"] + ".csv")
        assert sha256(path.read_bytes()).hexdigest() == r["source_sha256"]
    assert set(groups) == ({"rated"} if case == "pump" else {"rated", "idle"})
    assert all(len(group) == 20 and set(group.values()) == {2} for group in groups.values())
    assert truth == {
        "schema": "phm.autogen.event-truth.v1", "physical_id": run["physical_id"],
        "session_id": run["session_id"], "source_sha256": run["source_sha256"],
        "window_samples": 8, "sampling_hz": 1, "window_count": 10,
        "events": [{"event_id": "sustained_fault", "first_window": 6, "last_window": 8}],
    }
    assert truth["source_sha256"] == sha256((project / "observations.csv").read_bytes()).hexdigest()
