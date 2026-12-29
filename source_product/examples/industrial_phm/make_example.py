"""Generate synthetic, 1 Hz industrial fixtures. No field data or calibrated limits."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path
import random


EPOCH = datetime(2026, 1, 1, tzinfo=timezone.utc)
WINDOW = 8


def utc(seconds):
    return (EPOCH + timedelta(seconds=seconds)).strftime("%Y-%m-%dT%H:%M:%SZ")


def make_example(out: Path, case="pump"):
    """Create TRAIN, calibration, validation and replay files plus post-hoc truth."""
    if case not in ("pump", "compressor"):
        raise ValueError("expected pump or compressor")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    (out / "train").mkdir()
    (out / "calibration").mkdir()
    (out / "validation").mkdir()
    pump = case == "pump"
    equipment_id = f"synthetic_{case}"
    second = "motor_current" if pump else "oil_temperature"
    channels = ["pressure", second]
    units = {"pressure": "bar", second: "A" if pump else "degC"}
    floors = {"pressure": 0.1, second: 0.25 if pump else 1.0}
    centers = {"rated": (6, 12) if pump else (8, 70), "idle": (3, 45)}
    fault = "PUMP_LOAD" if pump else "HOT_LOW_PRESSURE"

    def write_json(name, body):
        (out / name).write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8",
                                newline="\n")

    def write_csv(path, start, mode, levels):
        # Noise, offsets and the two-sensor response are deliberately hypothetical.
        rng = random.Random(f"{case}:{path.name}:2026")
        pressure, other = centers[mode]
        with path.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["time_utc", *channels])
            for index, level in enumerate(levels):
                shift = level + rng.uniform(-0.25, 0.25)
                for sample in range(WINDOW):
                    p = pressure - floors["pressure"] * (shift + rng.uniform(-0.2, 0.2))
                    value = other + floors[second] * (shift + rng.uniform(-0.2, 0.2))
                    writer.writerow([utc(start + index*WINDOW + sample), f"{p:.5f}", f"{value:.5f}"])
        return hashlib.sha256(path.read_bytes()).hexdigest()

    modalities = ("pressure", "current" if pump else "temperature")
    write_json("equipment.json", {
        "schema": "phm.autogen.equipment.v1", "equipment_id": equipment_id,
        "family": "process_equipment", "time_field": "time_utc",
        "channels": [
            {"name": c, "modality": modality, "unit": units[c],
             "sampling_hz": 1, "available_at_decision": True}
            for c, modality in zip(channels, modalities)
        ],
    })
    write_json("trial.json", {
        "schema": "phm.autogen.trial.v1", "trial_id": f"{case}_trial",
        "equipment_id": equipment_id, "input_channels": channels,
        "task_type": "classification" if pump else "anomaly_detection",
        "labels": ["NORMAL", fault if pump else "ANOMALY"], "healthy_label": "NORMAL",
        "candidate_families": ["linear", "tree", "random_forest"] if pump else ["isolation_forest"],
        "validation_target": "unseen_physical_device" if pump else "future_same_device",
        "budget": {"max_trials": 6 if pump else 1, "max_fit_seconds": 120,
                   "max_memory_mb": 1024, "seed": 2026},
    })
    write_json("monitor.json", {
        "schema": "phm.autogen.monitor.v1", "window_samples": WINDOW,
        "statistics": {"pressure": "mean", second: "rms" if pump else "median"},
        "scale_floor": floors, "warning_z": 3.0, "alarm_z": 5.0,
        "clear_z": 2.0, "raise_windows": 2, "clear_windows": 2,
        "signatures": [{"fault_id": fault, "component": case, "exclusion_group": "load",
                        "requires": {"pressure": "LOW", second: "HIGH"}}],
    })

    def recording(role, rid, start, asset, mode, session, level, label):
        digest = write_csv(out / role.lower() / f"{rid}.csv", start, mode, [level])
        return {
            "role": role, "record_id": rid, "physical_id": asset,
            "environment_id": mode, "session_id": session,
            "start_utc": utc(start), "end_utc": utc(start + WINDOW),
            "source_sha256": digest, "label": label,
        }

    records = []
    dataset = {
        "schema": "phm.autogen.dataset.v1", "dataset_id": f"{case}_fixture",
        "equipment_id": equipment_id, "origin": "synthetic",
        "license": "synthetic_example_only", "records": records,
        "split_protocol": {"mode": "physical_group" if pump else "temporal_forward",
                           "embargo_seconds": 0 if pump else 3600},
    }
    for role in ("TRAIN", "VALIDATION"):
        training = role == "TRAIN"
        if pump:
            units_and_modes = [(f"pump_{n}", "rated")
                               for n in (range(1, 5) if training else (5, 6))]
        else:
            units_and_modes = [("compressor_1", mode) for mode in ("idle", "rated")]
        # Small load variations within each healthy compressor mode.
        levels = ((0, 0, 0, 6, 7, 8) if pump or not training
                  else (-0.8, -0.4, 0, 0.4, 0.8, 0.4, 0, -0.4, 0, 0.4, 0, -0.4))
        for asset, mode in units_and_modes:
            for level in levels:
                rid = f"r{len(records):03d}"
                start = 20 * len(records) + (0 if training else 86400)
                label = (fault if pump else "ANOMALY") if level >= 6 else "NORMAL"
                records.append(recording(role, rid, start, asset, mode,
                                         f"session_{rid}", level, label))
        write_json("train.json" if training else "audit.json", dataset)
        if training:
            # Two windows form one healthy calibration unit. Keep the original
            # TRAIN and validation index spaces (and all CSV seeds) untouched.
            calibration = []
            for mode in (("rated",) if pump else ("idle", "rated")):
                for group in range(20):
                    asset = f"pump_cal_{group}" if pump else "compressor_1"
                    session = f"cal_{mode}_{group}"
                    offset = 0 if pump else (group % 5 - 2) * 0.4
                    for level in (offset, -offset):
                        i = len(calibration)
                        calibration.append(recording(
                            "CALIBRATION", f"c{i:03d}", 43200 + i * WINDOW,
                            asset, mode, session, level, "NORMAL"))
            write_json("calibration.json", {**dataset, "records": records + calibration})

    # Single transient, progressive change, sustained excursion, two clear windows.
    levels = [0, 7, 0, 1, 4, 6, 7, 8, 0, 0]
    run = write_csv(out / "observations.csv", 172800, "rated", levels)
    card = {
        "schema": "phm.autogen.run.v1", "equipment_id": equipment_id,
        "physical_id": "pump_7" if pump else "compressor_1",
        "session_id": "replay", "environment_id": "rated", "units": units,
        "source_sha256": run,
    }
    write_json("run.json", card)
    # Only the sustained fault counts. A transient or a pre-onset OPEN is
    # outside the event, even if the alarm then remains active throughout.
    write_json("event-truth.json", {
        "schema": "phm.autogen.event-truth.v1", "physical_id": card["physical_id"],
        "session_id": card["session_id"], "source_sha256": run,
        "window_samples": WINDOW, "sampling_hz": 1, "window_count": len(levels),
        "events": [{"event_id": "sustained_fault", "first_window": 6, "last_window": 8}],
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--case", choices=("pump", "compressor"), default="pump")
    args = parser.parse_args()
    try:
        make_example(args.out, args.case)
    except FileExistsError:
        parser.error(f"Refusing to overwrite {args.out}")
