"""Three synthetic pump snapshots for offline model updates, including a bad batch."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
import shutil

if __package__:
    from .make_example import WINDOW, make_example, utc
else:
    from make_example import WINDOW, make_example, utc


DAY = 86_400
CENTERS = {"rated": (6.0, 12.0), "high_load": (6.13, 12.4)}
POLICY = {"min_devices": 2, "min_recall": 0.8, "max_false_alarm": 0.2,
          "max_regression": 0.0}


def _write(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8", newline="\n")


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _signal(path, start, mode, levels):
    # Inputs are simulated in bar and A. The same disturbance lowers pressure
    # and raises motor current. Each recording has its own deterministic noise.
    pressure, current = CENTERS[mode]
    rng = random.Random(f"fleet:{start}:{path.name}")
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["time_utc", "pressure", "motor_current"])
        for index, level in enumerate(levels):
            offset = level + rng.uniform(-0.04, 0.04)
            for i in range(WINDOW):
                p = pressure - 0.1 * (offset + rng.uniform(-0.1, 0.1))
                a = current + 0.25 * (offset + rng.uniform(-0.1, 0.1))
                writer.writerow([utc(start + index * WINDOW + i), f"{p:.5f}", f"{a:.5f}"])
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _extend(previous, target, *, bad):
    target.mkdir()
    for name in ("equipment.json", "monitor.json", "trial.json"):
        shutil.copyfile(previous / name, target / name)
    for name in ("train", "calibration"):
        shutil.copytree(previous / name, target / name)
    (target / "validation").mkdir()
    dataset = _read(previous / "train.json")
    train = dataset["records"]
    cal = [r for r in _read(previous / "calibration.json")["records"]
           if r["role"] == "CALIBRATION"]
    held = []
    start_day = 7 if bad else 3

    def series(role, asset, mode, levels, *, mislabel=False):
        records = {"TRAIN": train, "CALIBRATION": cal, "VALIDATION": held}[role]
        day = start_day + {"TRAIN": 0, "CALIBRATION": 1, "VALIDATION": 2}[role]
        for index, level in enumerate(levels):
            rid = f"{asset}_{index:02d}"
            start = day * DAY + len(records) * WINDOW
            path = target / role.lower() / (rid + ".csv")
            # The rejected example corrupts TRAIN labels only. Validation truth
            # always follows the simulated input, including in the bad snapshot.
            fault = level >= 6 and not (mislabel and level <= 8)
            records.append({
                "role": role, "record_id": rid, "physical_id": asset,
                "environment_id": mode, "session_id": f"session_{asset}",
                "start_utc": utc(start), "end_utc": utc(start + WINDOW),
                "source_sha256": _signal(path, start, mode, [level]),
                "label": "PUMP_LOAD" if fault else "NORMAL",
            })

    if bad:
        # 24 fault windows incorrectly marked healthy, then three correct labels.
        series("TRAIN", "pump_bad", "rated", [6, 7, 8] * 8 + [10, 11, 12], mislabel=True)
    else:
        for i in range(1, 4):
            series("TRAIN", f"pump_add_{i}", "high_load", [-0.1, 0, 0.1, 6, 7, 8])
        for i in range(20):
            offset = 0.2 + 0.05 * (i % 5)
            series("CALIBRATION", f"load_cal_{i}", "high_load", [-offset, offset])

    _write(target / "train.json", dataset)
    _write(target / "calibration.json", {**dataset, "records": train + cal})
    for mode in CENTERS:
        for i in range(2):
            asset = f"hold_{target.name}_{mode}_{i}"
            series("VALIDATION", asset, mode, [0, 0, 0, 6, 7, 8])
    _write(target / "audit.json", {**dataset, "records": train + held})

    # The new unit is already in TRAIN. Its later service session is for
    # inference only and cannot be counted as an unseen validation device.
    levels = [0, 0, 0, 0, 0, 6, 7, 8, 0, 0]
    digest = _signal(target / "observations.csv", (start_day + 3) * DAY,
                     "high_load", levels)
    run = {**_read(previous / "run.json"), "physical_id": "pump_add_1",
           "session_id": f"service_{target.name}", "environment_id": "high_load",
           "source_sha256": digest}
    _write(target / "run.json", run)
    _write(target / "event-truth.json", {
        "schema": "phm.autogen.event-truth.v1", "physical_id": run["physical_id"],
        "session_id": run["session_id"], "source_sha256": digest,
        "window_samples": WINDOW, "sampling_hz": 1, "window_count": len(levels),
        "events": [{"event_id": "sustained_fault", "first_window": 6, "last_window": 8}],
    })


def make_fleet(out: Path):
    """Write a fixed policy and three successive projects into a new folder."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    _write(out / "policy.json", POLICY)
    make_example(out / "base", "pump")
    _extend(out / "base", out / "next", bad=False)
    _extend(out / "next", out / "bad", bad=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        make_fleet(args.out)
    except FileExistsError:
        parser.error(f"Refusing to overwrite {args.out}")
