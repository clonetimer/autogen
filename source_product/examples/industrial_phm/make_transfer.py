"""Generate three append-only synthetic pump projects for few-shot transfer.

The new operating mode shifts both frequency and RMS. Faults shift the main
frequency up and the RMS either way. A global amplitude threshold cannot
separate the two classes. All values are illustrative, not field measurements.
"""
from __future__ import annotations

import argparse
import csv
from datetime import timedelta
import hashlib
import math
from pathlib import Path
import random
import shutil
from statistics import fmean

if __package__:
    from .make_example import EPOCH, utc
    from .make_fleet import DAY, POLICY, _read, _write
else:
    from make_example import EPOCH, utc
    from make_fleet import DAY, POLICY, _read, _write


HZ = 32  # Exactly one second per window.
MODES = {"rated": (2, 1.00), "high_load": (3, 1.08)}
EQUIPMENT = "synthetic_transfer_pump"
FAULT = "VIBRATION_FAULT"


def _cards(root):
    _write(root / "equipment.json", {
        "schema": "phm.autogen.equipment.v1", "equipment_id": EQUIPMENT,
        "family": "rotating_machinery", "time_field": "time_utc",
        "channels": [{"name": "vibration", "modality": "vibration", "unit": "mm/s",
                      "sampling_hz": HZ, "available_at_decision": True}],
    })
    _write(root / "trial.json", {
        "schema": "phm.autogen.trial.v1", "trial_id": "pump_transfer",
        "equipment_id": EQUIPMENT, "input_channels": ["vibration"],
        "task_type": "classification", "labels": ["NORMAL", FAULT],
        "healthy_label": "NORMAL", "validation_target": "unseen_physical_device",
        "candidate_families": ["linear", "cnn1d", "tcn", "gru"],
        "budget": {"max_trials": 6, "max_fit_seconds": 120,
                   "max_memory_mb": 1024, "seed": 2026},
    })
    _write(root / "monitor.json", {
        "schema": "phm.autogen.monitor.v1", "window_samples": HZ,
        "statistics": {"vibration": "rms"}, "scale_floor": {"vibration": 0.01},
        "warning_z": 3.0, "alarm_z": 5.0, "clear_z": 2.0,
        "raise_windows": 2, "clear_windows": 2,
        "signatures": [{"fault_id": f"VIBRATION_{direction}", "component": "pump",
                        "exclusion_group": "amplitude", "requires": {"vibration": direction}}
                       for direction in ("LOW", "HIGH")],
    })


def _signal(path, start, mode, windows):
    # A sign of zero is healthy. Center and scale *simulated* waveforms to
    # specify their RMS independently of the phases and secondary component.
    speed, center = MODES[mode]
    rng = random.Random(f"transfer:2026:{start}")
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["time_utc", "vibration"])
        for index, (sign, offset) in enumerate(windows):
            freq = speed + (7 if sign else 0)
            a, b = rng.random() * math.tau, rng.random() * math.tau
            wave = [math.sin(math.tau * freq * i / HZ + a)
                    + 0.15 * math.sin(math.tau * (freq + 3) * i / HZ + b)
                    + rng.uniform(-0.05, 0.05) for i in range(HZ)]
            mean = fmean(wave)
            rms = math.sqrt(fmean((x - mean) ** 2 for x in wave))
            scale = (center + 0.08 * sign + offset) / rms
            for i, x in enumerate(wave):
                tick = EPOCH + timedelta(seconds=start + index, microseconds=i * 1_000_000 // HZ)
                writer.writerow([tick.strftime("%Y-%m-%dT%H:%M:%S.%fZ"), f"{(x - mean) * scale:.9f}"])
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _balanced(repeats, *, corrupt=False):
    # Each block contains two normal and two fault windows. The deliberately
    # mislabelled batch represents a service team that only saw rising RMS.
    return [(sign, offset) for i in range(1, repeats + 1)
            for sign, offset in ((0, -0.001 * i), (0, 0.001 * i),
                                 (1 if corrupt else -1, -0.001 * i), (1, 0.001 * i))]


def _replay(root, start, asset, mode):
    windows = [(sign, 0.0) for sign in (0, 0, 0, 0, 0, 1, 1, 1, 0, 0)]
    digest = _signal(root / "observations.csv", start, mode, windows)
    session = f"service_{root.name}"
    _write(root / "run.json", {
        "schema": "phm.autogen.run.v1", "equipment_id": EQUIPMENT,
        "physical_id": asset, "environment_id": mode, "session_id": session,
        "units": {"vibration": "mm/s"}, "source_sha256": digest,
    })
    _write(root / "event-truth.json", {
        "schema": "phm.autogen.event-truth.v1", "physical_id": asset,
        "session_id": session, "source_sha256": digest,
        "window_samples": HZ, "sampling_hz": HZ, "window_count": len(windows),
        "events": [{"event_id": "sustained_fault", "first_window": 6, "last_window": 8}],
    })


def _snapshot(root, previous, day):
    root.mkdir()
    _cards(root)
    (root / "validation").mkdir()
    held = []
    if previous is None:
        (root / "train").mkdir()
        (root / "calibration").mkdir()
        dataset = {
            "schema": "phm.autogen.dataset.v1", "dataset_id": "pump_transfer_fixture",
            "equipment_id": EQUIPMENT, "origin": "synthetic",
            "license": "synthetic_example_only", "records": [],
            "split_protocol": {"mode": "physical_group", "embargo_seconds": 0},
        }
        cal = []
    else:
        for name in ("train", "calibration"):
            shutil.copytree(previous / name, root / name)
        dataset = _read(previous / "train.json")
        cal = _read(previous / "calibration.json")["records"][len(dataset["records"]):]
    train = dataset["records"]

    def series(role, asset, mode, windows, *, invert=False):
        records = {"TRAIN": train, "CALIBRATION": cal, "VALIDATION": held}[role]
        start_day = day + {"TRAIN": 0, "CALIBRATION": 1, "VALIDATION": 2}[role]
        random.Random(f"order:{start_day}:{len(records)}").shuffle(windows)
        for index, window in enumerate(windows):
            rid = f"{asset}_{index:02d}"
            start = start_day * DAY + len(records)
            path = root / role.lower() / f"{rid}.csv"
            records.append({
                "role": role, "record_id": rid, "physical_id": asset,
                "environment_id": mode, "session_id": f"session_{asset}",
                "start_utc": utc(start), "end_utc": utc(start + 1),
                "source_sha256": _signal(path, start, mode, [window]),
                "label": FAULT if bool(window[0]) != invert else "NORMAL",
            })

    bad = root.name == "bad"
    mode = "rated" if previous is None else "high_load"
    prefix, devices, blocks = {"base": ("source", 4, 3), "next": ("add", 3, 1),
                               "bad": ("wrong", 3, 3)}[root.name]
    for i in range(1, devices + 1):
        series("TRAIN", f"pump_{prefix}_{i}", mode, _balanced(blocks, corrupt=bad), invert=bad)
    if not bad:
        # Confirmed healthy units sweep the tolerance band out to ±0.0042 mm/s.
        for i in range(20):
            offset = 0.001 + (i % 5) * 0.0008
            series("CALIBRATION", f"cal_{mode}_{i}", mode, [(0, -offset), (0, offset)])
    for regime in sorted({r["environment_id"] for r in train}):
        for i in range(2):
            series("VALIDATION", f"hold_{root.name}_{regime}_{i}", regime, _balanced(3))
    _write(root / "train.json", dataset)
    _write(root / "calibration.json", {**dataset, "records": train + cal})
    _write(root / "audit.json", {**dataset, "records": train + held})
    _replay(root, (day + 3) * DAY, f"pump_{prefix}_1", mode)


def make_transfer(out: Path):
    """Write the fixed policy and three successive projects in a new folder."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    _write(out / "policy.json", POLICY)
    _snapshot(out / "base", None, 0)
    _snapshot(out / "next", out / "base", 4)
    _snapshot(out / "bad", out / "next", 8)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        make_transfer(args.out)
    except FileExistsError:
        parser.error(f"Refusing to overwrite {args.out}")
