"""Generate field-intake examples with `python -m examples.semantics.field_cases --out DIR`.

compressor links historian tags to later work orders. inspection links decisions
on paperless rounds to later lab results. late corrupts one receipt. weak,
aggregated and alarm_only are pre-collection scenarios without sample files.

All data are synthetic. The waveforms and oil assay equations test information
requirements and provenance. They do not model physical faults or establish
diagnostic thresholds. Neither example forecasts a future maintenance outcome.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta
from pathlib import Path
import random

from phm_design.composition import default_components, write_cards
from phm_design.composition.documents import write_folder
from phm_design.design_input.samples import index_header
from phm_design.semantics.intake import headers


_SPLITS = (("train", range(1, 5)), ("validation", range(5, 8)))
_CUTOFF = "2026-05-20T00:00:00Z"


def _stamp(time):
    return time.isoformat(timespec="microseconds") + "Z"


def _write(path, header, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def _setup(path, asset, inputs, task, obs, needs):
    data = dict(schema="phm.autogen.data.v1", project_id=asset,
                asset=dict(type_id=asset, family="rotating_machinery",
                           description="合成演示数据，规则与数值不代表实际故障机理或现场门槛。"),
                input=inputs, data=dict(origin="synthetic", license="generated_example_only",
                                        split="physical_group", embargo_seconds=0))
    metric = "mae" if task["kind"] == "regression" else "worst_recall_specificity"
    cards = dict(data=data, task=dict(schema="phm.autogen.task.v1", task=task,
                                      objective=dict(metric=metric)),
                 components=default_components(),
                 strategy=dict(schema="phm.autogen.strategy.v1", mode="initial", optimizer="adam",
                               learning_rate=0.03, steps=32, seed=11, max_candidates=6,
                               max_nodes=24, max_depth=2, allow_parallel=True,
                               max_parameters=4096, max_macs=10_000_000, max_memory_mb=512,
                               max_fit_seconds=120))
    write_cards(cards, path / "cards")
    write_folder(path / "info", {"observations.json": obs, "needs.json": needs})
    raw = path / "raw"
    raw.mkdir()
    return raw


def _compressor(path):
    inputs = dict(layout="sequence", time_field="time_utc", window_samples=32,
                  channels=[dict(name="pressure", modality="pressure", unit="kPa",
                                 sampling_hz=32, available_at_decision=True)])
    task = dict(kind="classification", target="ripple_class",
                definition="判别当前一秒出口压力波形的模拟状态。NORMAL 为同向成对，RIPPLE 为正负交替。",
                label_source="模拟复核工单在窗口结束两小时后逐条确认，两类均有记录。无工单不代表正常。",
                labels=["NORMAL", "RIPPLE"], healthy_label="NORMAL")
    sources = [
        dict(id="history", kind="historian", form="long_csv", permission="approved",
             availability="online", description="出口压力点表，保留采样时刻、到达时刻和质量码。"),
        dict(id="tickets", kind="work_order", form="event_csv", permission="approved",
             availability="offline", description="复核工单只提供事后监督，按设备和记录标识双键关联。"),
        dict(id="thermal", kind="inspection", form="image", permission="unknown",
             availability="unknown", description="红外巡检照片未确认可用性，仅在清单中登记。"),
    ]
    obs = dict(schema="phm.autogen.observations.v1", adapter="historian", as_of_utc=_CUTOFF,
               sources=sources,
               bindings=[dict(channel="pressure", source="history", field="PT_OUT", unit="kPa",
                              representation="raw", sampling_hz=32, max_delay_s=0.125)],
               label=dict(source="tickets", field="target", verification="confirmed"))
    needs = dict(schema="phm.autogen.needs.v1", target=task["target"],
                 decision="一秒观测结束后 250 毫秒内判断该窗口是否有模拟交替脉动。",
                 action="将待复核波形及工况提交给运维人员查验。",
                 decision_delay_s=0.25, horizon_s=0, requirements=[
                     dict(id="adjacency", information="local_order", channels=["pressure"],
                          priority="required", min_samples=32, min_hz=32,
                          rationale="成对和交替波形有相同的幅值分布，需分辨相邻采样点的顺序。"),
                     dict(id="baseline", information="level", channels=["pressure"],
                          priority="preferred", min_samples=1, min_hz=0,
                          rationale="保留平均压力，为比较负载背景提供参照。"),
                 ])
    if path.name == "alarm_only":
        obs["sources"] = [dict(id="alarms", kind="alarm", form="event_csv", permission="approved",
                               availability="online", description="只有告警时间和事件码，没有压力波形和工单结论。")]
        obs["bindings"] = []
        obs["label"] = dict(source="alarms", field="target", verification="weak")
    elif path.name == "weak":
        obs["sources"][1]["description"] = "只有待排查现象，没有现场复核的设备状态。"
        obs["label"]["verification"] = "weak"
    elif path.name == "aggregated":
        obs["sources"][0]["description"] = "仅保存每秒均值，原始压力时序已被覆盖。"
        obs["bindings"][0].update(field="PT_OUT_AVG", representation="mean", sampling_hz=1)
    raw = _setup(path, "synthetic_compressor", inputs, task, obs, needs)
    if path.name in ("compressor", "late"):
        _pressure_tables(raw, late=path.name == "late")


def _pressure_tables(raw, *, late):
    # Within each operating point, both labels have the same multiset of
    # values, endpoints, duration and scale. Only their order differs.
    for split, machines in _SPLITS:
        windows, points, orders = [], [], []
        for machine in machines:
            device = f"unit_{machine:02d}"
            for index in range(8):
                record = f"window_{machine:02d}_{index:02d}"
                start = datetime(2026, 2, machine, 8 + index)
                end = start + timedelta(seconds=1)
                windows.append([record, device, f"run_{machine:02d}", "loaded",
                                _stamp(start), _stamp(end)])
                pair = index // 2
                alternating = (index + machine + pair) % 2
                base = 700 + (pair - 2) * 0.5
                a = (32 + machine * 4 + pair) / 8 * (-1 if pair % 2 else 1)
                period = (a, -a, a, -a) if alternating else (a, a, -a, -a)
                offsets = (0,) * 4 + period * 5 + (0,) * 8
                for tick, offset in enumerate(offsets):
                    event = start + timedelta(microseconds=tick * 31_250)
                    arrival = event + timedelta(milliseconds=60 + tick % 5)
                    if late and machine == 1 and index == 0 and tick == 31:
                        arrival = end + timedelta(milliseconds=251)
                    points.append([device, "history", "PT_OUT", _stamp(event), _stamp(arrival),
                                   base + offset, "kPa", "GOOD"])
                orders.append([f"wo_{record}", device, record, "tickets",
                               _stamp(end + timedelta(hours=2)), "CONFIRMED",
                               "RIPPLE" if alternating else "NORMAL"])
        # A different order in the work-order export rules out a positional join.
        for field, rows in (("windows", windows), ("points", points), ("orders", reversed(orders))):
            _write(raw / f"{split}.{field}.csv", headers()[f"train.{field}.csv"], rows)


def _inspection(path):
    inputs = dict(layout="tabular", channels=[
        dict(name="particles", modality="particle_count", unit="1/mL", available_at_decision=True),
        dict(name="oil_hours", modality="runtime", unit="h", available_at_decision=True),
    ])
    task = dict(kind="regression", target="iron_concentration", unit="mg/kg",
                definition="估计巡检时所取油样的铁浓度。模拟标签含设备差异和随机测量偏差。",
                label_source="同一份油样的模拟实验室复核结果，次日确认。")
    obs = dict(schema="phm.autogen.observations.v1", adapter="v7", as_of_utc=_CUTOFF, sources=[
        dict(id="rounds", kind="inspection", form="table_csv", permission="approved",
             availability="online", description="电子点检表，现场仪表读数与上次换油后的运行小时数。"),
        dict(id="assays", kind="lab", form="table_csv", permission="approved",
             availability="offline", description="实验室结果按油样编号追溯，只用于训练与评估。"),
    ], bindings=[dict(channel=c["name"], field=c["name"], source="rounds", unit=c["unit"],
                      representation="snapshot", max_delay_s=60) for c in inputs["channels"]],
        label=dict(source="assays", field="target", verification="confirmed"))
    needs = dict(schema="phm.autogen.needs.v1", target=task["target"],
                 decision="巡检采样结束后两分钟内估计本次油样的铁浓度。",
                 action="辅助安排油样送检复核的优先级。", decision_delay_s=120, horizon_s=0,
                 requirements=[
                     dict(id="readings", information="tabular_value", channels=["particles", "oil_hours"],
                          priority="required", min_samples=1, min_hz=0,
                          rationale="两项读数均在采样后两分钟内可得，不需未来点检结果。"),
                     dict(id="load", information="channel_interaction", channels=["particles", "oil_hours"],
                          priority="preferred", min_samples=1, min_hz=0,
                          rationale="检查颗粒读数与铁浓度的关系是否随油品运行时长而变化。"),
                 ])
    raw = _setup(path, "synthetic_gearbox", inputs, task, obs, needs)
    rng = random.Random(2406)
    for split, machines in _SPLITS:
        rows, receipts = [], []
        for machine in machines:
            device = f"gearbox_{machine:02d}"
            hours = rng.randrange(30, 101)
            bias = rng.uniform(-1, 1)
            for i in range(12):
                record = f"sample_{machine:02d}_{i:02d}"
                end = datetime(2026, 1, 1, 8, machine) + timedelta(days=7 * i)
                start = end - timedelta(minutes=2)
                hours += rng.randrange(80, 141)
                particles = rng.randrange(150, 1301)
                iron = 4 + 0.02 * particles * (1 + hours / 1600) + bias + rng.uniform(-0.7, 0.7)
                rows.append([record, device, f"round_{machine}_{i}", "steady", _stamp(start),
                             _stamp(end), f"{iron:.4f}", particles, hours])
                receipts.append([record, device, _stamp(end + timedelta(seconds=30)), "assays",
                                 "lab_" + record, _stamp(end + timedelta(days=1)), "CONFIRMED"])
        _write(raw / f"{split}.csv", index_header({"input": inputs, "task": task}, split.upper()), rows)
        _write(raw / f"{split}.availability.csv", headers()["train.availability.csv"], receipts)


def make_cases(root):
    """Create an independent case tree. Never reuse an existing directory."""
    root = Path(root)
    root.mkdir(parents=True)
    for name in ("compressor", "late", "weak", "aggregated", "alarm_only"):
        _compressor(root / name)
    _inspection(root / "inspection")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        make_cases(args.out)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
