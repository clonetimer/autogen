"""Two different decision tasks over byte-identical synthetic feeder telemetry.

From the source root run python -m examples.composition.paired --out new-directory.
Only the task document and the target column in each index differ.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta
from pathlib import Path
import random

from phm_design.composition import default_components, write_cards

_PHASES = ("EARLY", "MIDDLE", "LATE")
_INDEX = ("record_id", "physical_id", "session_id", "environment_id",
          "start_utc", "end_utc", "target")


def _cards(name):
    if name == "phase":
        task = dict(kind="classification", target="load_peak_phase", labels=list(_PHASES),
                    definition="在一秒周期结束时判断负荷峰属于第 1–5、6–10 或 11–16 个采样点。",
                    label_source="合成器设定的负荷峰位置，按单周期分成早、中、晚三类。")
        metric = "macro_f1"
    else:
        task = dict(kind="regression", target="finished_mass", unit="g",
                    definition="在一秒周期结束时估计本次出料的成品净重。",
                    label_source="模拟下线秤的读数，含设备偏差与独立称量扰动，周期结束后获得。")
        metric = "mae"
    return {
        "data": {
            "schema": "phm.autogen.data.v1", "project_id": "paired_feeder_fixture",
            "asset": {"type_id": "synthetic_feeder", "family": "process_equipment",
                      "description": "合成定量给料机，所有参数均为演示值。"},
            "input": {
                "layout": "sequence", "time_field": "time_utc", "window_samples": 16,
                "channels": [
                    {"name": "motor_current", "modality": "current", "unit": "A",
                     "available_at_decision": True, "sampling_hz": 16},
                    {"name": "screw_speed", "modality": "speed", "unit": "rpm",
                     "available_at_decision": True, "sampling_hz": 16},
                ],
            },
            "data": {"origin": "synthetic", "license": "synthetic_example_only",
                     "split": "physical_group", "embargo_seconds": 0},
        },
        "task": {"schema": "phm.autogen.task.v1", "task": task, "objective": {"metric": metric}},
        "components": default_components(),
        "strategy": {
            "schema": "phm.autogen.strategy.v1", "mode": "initial", "optimizer": "adam",
            "learning_rate": 0.02, "steps": 32, "max_candidates": 6, "max_nodes": 24,
            "max_parameters": 4096, "max_macs": 10_000_000, "max_memory_mb": 1024,
            "max_fit_seconds": 120, "seed": 2026, "max_depth": 2, "allow_parallel": True,
        },
    }


def _stamp(t):
    return t.isoformat(timespec="microseconds") + "Z"


def _csv(path, header, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def make_paired(root: Path) -> None:
    """Write independent copies, never links, to make task-specific edits safe."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    tasks = ("phase", "mass")
    for name in tasks:
        write_cards(_cards(name), root / name / "cards")
        (root / name / "samples" / "signals").mkdir(parents=True)
    rng = random.Random(2026)
    # Cross each cycle phase with all four speed settings on every machine.
    for split, devices in (("train", range(1, 5)), ("validation", range(5, 8))):
        rows = {name: [] for name in tasks}
        for machine in devices:
            device = f"feeder_{machine:02d}"
            offset = rng.uniform(-0.06, 0.06)
            combinations = [(i, speed) for i in range(3) for speed in (65, 85, 105, 125)]
            rng.shuffle(combinations)
            for cycle, (phase, speed) in enumerate(combinations):
                rid = f"cycle_{machine:02d}_{cycle:02d}"
                start = datetime(2026, 1, machine, 8, 0, cycle)
                index = [rid, device, "run_" + device, "batch", _stamp(start),
                         _stamp(start + timedelta(seconds=1))]
                peak = (2, 7, 12)[phase] + rng.randint(-1, 1)
                speed += rng.uniform(-3, 3)
                window = []
                for tick in range(16):
                    time = _stamp(start + timedelta(microseconds=tick * 62_500))
                    pulse = max(0, 1 - abs(tick - peak) / 2)
                    load = 0.75 if tick <= peak else 0.1
                    current = 1.2 + offset + load + 1.1 * pulse + rng.uniform(-0.02, 0.02)
                    rpm = speed - 3 * pulse + rng.uniform(-0.5, 0.5)
                    window.append([time, f"{current:.6f}", f"{rpm:.6f}"])
                # Both labels use the latent cycle. No downstream scale value enters a sensor.
                mass = 30 + 0.65 * speed + 3 * offset + rng.uniform(-0.35, 0.35)
                rows["phase"].append([*index, _PHASES[phase]])
                rows["mass"].append([*index, f"{mass:.4f}"])
                for name in tasks:
                    path = root / name / "samples" / "signals" / f"{rid}.csv"
                    _csv(path, ["time_utc", "motor_current", "screw_speed"], window)
        for name in tasks:
            _csv(root / name / "samples" / f"{split}.csv", _INDEX, rows[name])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        make_paired(args.out)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
