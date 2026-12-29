"""Generate six synthetic design inputs. No measurements or field limits.

Run from the source root with python -m examples.design_input.make_bundles
--out <new-directory>. Replace pump-update's placeholder parent_version
with the active version from the initial registration before updating.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import random
import shutil
import sys
from tempfile import TemporaryDirectory

if not __package__:  # Also support executing this file directly.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from examples.industrial_phm.make_adaptation import make_adaptation
from examples.industrial_phm.make_example import utc


INDEX = ("record_id", "physical_id", "session_id", "environment_id", "start_utc", "end_utc")


def _csv(path, header, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def _contract(folder, body):
    folder.mkdir()
    if body["input"]["layout"] == "sequence":
        (folder / "signals").mkdir()
    with (folder / "contract.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(body, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _pump(out, source):
    """Project the previous release's cumulative snapshots onto disjoint batches."""
    base = source / "base"
    asset = _read(base / "equipment.json")
    trial = _read(base / "trial.json")
    monitor = _read(base / "monitor.json")
    dataset = _read(base / "train.json")
    split = dataset["split_protocol"]
    contract = {
        "schema": "phm.autogen.design-input.v1", "project_id": dataset["dataset_id"],
        "asset": {"type_id": asset["equipment_id"], "family": asset["family"]},
        "task": {
            "kind": trial["task_type"], "target": "pump_state",
            "definition": "判断当前一秒振动窗是否含有合成振动故障。",
            "label_source": "模拟器注入的故障状态",
            "labels": trial["labels"], "healthy_label": trial["healthy_label"],
        },
        "input": {
            "layout": "sequence", "time_field": asset["time_field"],
            "window_samples": monitor["window_samples"],
            "channels": [
                {**c, "statistic": monitor["statistics"][c["name"]],
                 "scale_floor": monitor["scale_floor"][c["name"]]}
                for c in asset["channels"]
            ],
        },
        "data": {"origin": dataset["origin"], "license": dataset["license"],
                 "split": split["mode"], "embargo_seconds": split["embargo_seconds"]},
        "objective": {"metric": "worst_recall_specificity"},
        "budget": {**trial["budget"], "max_parameters": 4096},
        "monitor": {key: monitor[key] for key in
                    ("warning_z", "alarm_z", "clear_z", "raise_windows", "clear_windows")},
        "search": {"encoders": trial["candidate_families"], "spectral_fusion": True,
                   "widths": [6, 10], "kernels": [3, 5], "steps": 32, "transfer_steps": 10},
        "acceptance": {**_read(source / "policy.json"), "alpha": 0.1},
    }
    emitted = set()
    for name, snapshot in (("pump", base), ("pump-update", source / "next")):
        folder = out / name
        lifecycle = {"mode": "initial"}
        cards = {"train": "train", "calibration": "calibration", "validation": "audit"}
        if name == "pump-update":
            lifecycle = {"mode": "update", "parent_version": "0" * 64,
                         "trigger": "new_devices", "use_unlabeled": True}
            cards["unlabeled"] = "unlabeled"
        _contract(folder, {**contract, "lifecycle": lifecycle})
        for role, card in cards.items():
            labeled = role != "unlabeled"
            root = snapshot if labeled else source / "next-unlabeled"
            rows = []
            for record in _read(root / f"{card}.json")["records"]:
                rid = record["record_id"]
                if rid in emitted or (labeled and record["role"] != role.upper()):
                    continue
                emitted.add(rid)
                shutil.copyfile(root / role / f"{rid}.csv", folder / "signals" / f"{rid}.csv")
                row = [record[key] for key in INDEX]
                if labeled:
                    row.append(record["label"])
                rows.append(row)
            _csv(folder / f"{role}.csv", [*INDEX, "target"] if labeled else INDEX, rows)


def _example(name, family, task, metric, channels, trials=3):
    return {
        "schema": "phm.autogen.design-input.v1", "project_id": f"synthetic_{name}",
        "asset": {"type_id": f"synthetic_{name}", "family": family},
        "task": task,
        "input": {"layout": "tabular", "channels": [
            {"name": key, "modality": modality, "unit": unit, "available_at_decision": True}
            for key, modality, unit in channels
        ]},
        "data": {"origin": "synthetic", "license": "synthetic_example_only",
                 "split": "physical_group", "embargo_seconds": 0},
        "objective": {"metric": metric},
        "budget": {"max_trials": trials, "max_fit_seconds": 120, "max_memory_mb": 1024,
                   "seed": 2026},
        "lifecycle": {"mode": "initial"},
    }


def _start(machine, i):
    return machine * 86400 + 60 * i


def _index(name, machine, i, duration=1):
    asset = f"{name}_{machine:02d}"
    start = _start(machine, i)
    return [f"r_{asset}_{i:02d}", asset, f"s_{asset}", "rated", utc(start), utc(start + duration)]


def _furnace(folder):
    contract = _example("furnace", "process_equipment", {
        "kind": "anomaly_detection", "target": "thermal_state",
        "definition": "检测稳态保温期间温度与加热电流相对健康基线的偏离。",
        "label_source": "合成稳态工况。训练集仅包含正常窗。",
        "labels": ["NORMAL", "DEVIATION"], "healthy_label": "NORMAL",
    }, "health_deviation", [
        ("chamber_temperature", "temperature", "degC"), ("heater_current", "current", "A")
    ], trials=1)
    spec = contract["input"]
    spec.update(layout="sequence", time_field="time_utc", window_samples=16)
    spec["channels"][0].update(sampling_hz=1, statistic="mean", scale_floor=0.5)
    spec["channels"][1].update(sampling_hz=1, statistic="rms", scale_floor=0.1)
    contract["monitor"] = {"warning_z": 3, "alarm_z": 5, "clear_z": 2,
                           "raise_windows": 2, "clear_windows": 2}
    _contract(folder, contract)
    rng = random.Random(2026)
    rows = []
    for machine in range(1, 5):
        for i in range(10):
            index = _index("furnace", machine, i, spec["window_samples"])
            rows.append([*index, "NORMAL"])
            start = _start(machine, i)
            offset = rng.uniform(-1.5, 1.5)
            samples = []
            for tick in range(spec["window_samples"]):
                temp = 750 + 0.1 * machine + offset + rng.uniform(-0.3, 0.3)
                current = 24 - 0.15 * offset + rng.uniform(-0.1, 0.1)
                samples.append([utc(start + tick), f"{temp:.5f}", f"{current:.5f}"])
            _csv(folder / "signals" / f"{index[0]}.csv",
                 [spec["time_field"], *(c["name"] for c in spec["channels"])], samples)
    _csv(folder / "train.csv", [*INDEX, "target"], rows)


def _tables(out):
    quality = _example("lathe", "machine_tools", {
        "kind": "regression", "target": "finished_diameter", "unit": "mm",
        "definition": "用加工结束前的工艺参数估计工件的成品外径。",
        "label_source": "模拟下线量仪读数",
    }, "mae", [("feed", "speed", "mm/min"), ("spindle_speed", "speed", "rpm"),
               ("coolant_temperature", "temperature", "degC")])
    sorting = _example("sorter", "material_handling", {
        "kind": "classification", "target": "sorter_state",
        "definition": "判断分拣机当前周期正常、输送带打滑或卡料。",
        "label_source": "模拟器预设工况", "labels": ["NORMAL", "SLIP", "JAM"],
        "healthy_label": "NORMAL",
    }, "macro_f1", [("belt_speed", "speed", "m/s"), ("drive_current", "current", "A")])
    life = _example("bearing", "rotating_machinery", {
        "kind": "remaining_life", "target": "follow_up_hours", "unit": "h",
        "definition": "从窗口结束至失效或随访终止的时间。1 表示已失效，0 表示右删失。",
        "label_source": "模拟轴承寿命与独立随访截止时间",
    }, "concordance", [("operating_hours", "duration", "h"), ("velocity_rms", "vibration", "mm/s")])

    rng = random.Random(2026)
    parts, cycles, bearings = [], [], []
    for machine in range(1, 5):
        states = sorting["task"]["labels"] * 5
        rng.shuffle(states)
        for i, state in enumerate(states):
            feed, speed, temp = rng.randint(80, 120), rng.randint(900, 1100), rng.randint(20, 30)
            diameter = (25 + 0.001 * (feed - 100) - 0.0002 * (speed - 1000)
                        + 0.003 * (temp - 25) + 0.001 * machine + rng.gauss(0, 0.003))
            parts.append([*_index("lathe", machine, i), f"{diameter:.6f}", feed, speed, temp])
            velocity, amps = {"NORMAL": (1.8, 4), "SLIP": (1, 3), "JAM": (0.1, 7)}[state]
            cycles.append([*_index("sorter", machine, i), state,
                           f"{velocity + rng.uniform(-0.08, 0.08):.5f}",
                           f"{amps + rng.uniform(-0.4, 0.4):.5f}"])
    for machine in range(1, 9):
        elapsed = 120 * machine
        failure = 1200 - elapsed + rng.randint(-60, 60)
        cutoff = rng.randint(300, 850)
        bearings.append([*_index("bearing", machine, 0), min(failure, cutoff),
                         int(failure <= cutoff), elapsed, f"{rng.uniform(1, 2) + elapsed / 500:.5f}"])
    for name, contract, rows in (("quality", quality, parts), ("sorting", sorting, cycles),
                                 ("life", life, bearings)):
        _contract(out / name, contract)
        header = [*INDEX, "target"]
        if contract["task"]["kind"] == "remaining_life":
            header.append("event_observed")
        header.extend(c["name"] for c in contract["input"]["channels"])
        _csv(out / name / "train.csv", header, rows)


def make_bundles(out: Path):
    """Write self-contained fixtures under a new directory without overwriting input."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(dir=out) as tmp:
        source = Path(tmp) / "snapshots"
        make_adaptation(source)
        _pump(out, source)
    _furnace(out / "furnace")
    _tables(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        make_bundles(args.out)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
