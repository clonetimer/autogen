"""Generate a standalone, unlabeled motor vibration case using only the standard library.

Run `python -m examples.semantics.waveforms --out new-case` from the source root.
Each simulated two-second acquisition is cut into adjacent quarter-second windows.
The two operating regimes describe load, not machine condition. No task, fault
annotations, future measurements or online availability times are supplied.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta
from math import exp, sin, tau
from pathlib import Path
import random

from phm_design.composition import default_components, validate_document
from phm_design.composition.documents import write_folder
from phm_design.design_input.samples import index_header


_HZ = 512
_SAMPLES = 128
_CHANNELS = ("acc_x", "acc_y")


def _documents(root):
    channels = [dict(name=name, modality="acceleration", sampling_hz=_HZ,
                     unit="m/s^2", available_at_decision=True) for name in _CHANNELS]
    spec = dict(layout="sequence", time_field="time_utc", window_samples=_SAMPLES, channels=channels)
    data = dict(schema="phm.autogen.data.v1", project_id="motor_vibration_survey",
                asset=dict(type_id="synthetic_motor", family="rotating_machinery",
                           description="合成电机双轴加速度。仅在离线文件交付后分析，未标注设备健康状态。"),
                input=spec, data=dict(origin="synthetic", license="generated_example_only",
                                      split="physical_group", embargo_seconds=0))
    strategy = dict(schema="phm.autogen.strategy.v1", mode="initial", optimizer="adam",
                    learning_rate=0.01, steps=32, seed=23, max_candidates=6,
                    max_nodes=24, max_depth=2, allow_parallel=True, max_parameters=4096,
                    max_macs=10_000_000, max_memory_mb=512, max_fit_seconds=120)
    cards = dict(data=data, components=default_components(), strategy=strategy)
    for name, doc in cards.items():
        validate_document(name, doc)
    write_folder(root / "cards", {name + ".json": doc for name, doc in cards.items()})
    survey = dict(schema="phm.autogen.observations.v1", adapter="v7",
                  as_of_utc="2026-05-20T00:00:00Z",
                  sources=[dict(id="recorder", kind="waveform", form="wave_csv",
                                permission="approved", availability="offline",
                                description="模拟巡检记录仪的双轴同步采样文件。仅含采样时刻，未知在线传输延迟。")],
                  bindings=[dict(channel=c["name"], source="recorder", field=c["name"],
                                 representation="raw", sampling_hz=_HZ,
                                 unit=c["unit"], max_delay_s=None) for c in channels],
                  label=None)
    write_folder(root / "info", {"observations.json": survey})
    return spec


def _stamp(start, sample):
    # Each timestamp is rounded independently. Do not accumulate rounded periods.
    current = start + timedelta(microseconds=round(sample * 1_000_000 / _HZ))
    return current.isoformat(timespec="microseconds") + "Z"


def _session(start, machine, regime, rng):
    """Keep phase continuous across cuts. Vary gain, harmonic content and a short transient."""
    speed = 23.5 + 0.2 * machine + 0.7 * regime
    shift = rng.uniform(0, tau)
    gain = (0.36 + 0.06 * machine) * (1 + 0.5 * regime)
    pulse_center = rng.uniform(0.25, 1.75)
    for sample in range(8 * _SAMPLES):
        t = sample / _HZ
        phase = tau * speed * t + shift
        envelope = gain * (1 + 0.12 * sin(tau * 1.5 * t))
        pulse = exp(-((t - pulse_center) / 0.025) ** 2) * sin(tau * 121 * t)
        x = envelope * (sin(phase) + 0.20 * sin(2 * phase) + 0.65 * pulse)
        y = envelope * (0.76 * sin(phase + 0.8) + 0.15 * sin(3 * phase) - 0.32 * pulse)
        yield [_stamp(start, sample), f"{x + rng.uniform(-0.025, 0.025):.6f}",
               f"{y + rng.uniform(-0.025, 0.025):.6f}"]


def _csv(path, header, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def make_waveforms(root):
    """Write one new offline input directory. Never infer labels from operating regimes."""
    root = Path(root)
    root.mkdir(parents=True)
    spec = _documents(root)
    raw = root / "raw"
    (raw / "signals").mkdir(parents=True)
    rng = random.Random(202604)
    records = []
    for machine in range(1, 4):
        device = f"motor_{machine:02d}"
        for regime, load in enumerate(("load_A", "load_B")):
            start = datetime(2026, 4, machine, 8 + regime)
            session = f"run_{machine:02d}_{regime:02d}"
            points = list(_session(start, machine, regime, rng))
            for i in range(0, len(points), _SAMPLES):
                rid = f"window_{len(records) + 1:04d}"
                records.append([rid, device, session, load, _stamp(start, i), _stamp(start, i + _SAMPLES)])
                _csv(raw / "signals" / f"{rid}.csv", [spec["time_field"], *_CHANNELS],
                     points[i:i + _SAMPLES])
    _csv(raw / "unlabeled.csv", index_header({"input": spec}, "UNLABELED"), records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        make_waveforms(args.out)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
