"""P5 synthetic exchanger cohorts under offset, noise and load variation.

One independent 16-second cycle resets the cooling state. The pump has a
single active interval. Only an intervention during that interval can change
the nominal differential reading. Profile, identity and intervention timing
are never features. All devices are synthetic, with no claim of field realism.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .thermal_study import knowledge as _base_knowledge


TRAIN_IDS = tuple(f"p5_train_{i}" for i in range(1, 7))
VALIDATION_IDS = tuple(f"p5_valid_{i}" for i in range(1, 7))
# Disjoint, reproducible streams, including between splits in a single profile.
_DEVICES = {name: (i // 2, base + i) for base, names in
            ((531200, TRAIN_IDS), (531300, VALIDATION_IDS)) for i, name in enumerate(names)}


@dataclass(frozen=True)
class _Profile:
    name: str
    zero_limit: float  # device offset is uniform on [-limit, limit], in K
    cycle_zero_sd: float
    delta_sd: float
    thermometer_sd: float
    gain: tuple[float, float] = (1.7, 2.5)
    response: tuple[float, float] = (0.18, 0.30)
    load: tuple[float, float] = (0.95, 1.05)
    inlet_cycle_sd: float = 2.
    inlet_ripple_sd: float = 0.5


_PROFILES = (
    _Profile("offset", 0.28, 0.12, 0.14, 0.04),
    _Profile("noise", 0.10, 0.07, 0.27, 0.07),
    _Profile("load", 0.15, 0.09, 0.18, 0.05, gain=(1.4, 2.8), response=(0.16, 0.32),
             load=(0.72, 1.28), inlet_cycle_sd=2.6, inlet_ripple_sd=0.7),
)


def _identity(name):
    if type(name) is not str or name not in _DEVICES:
        raise ValueError("UNKNOWN_SHIFT_DEVICE")
    index, seed = _DEVICES[name]
    return _PROFILES[index], seed


def profile(name: str) -> str:
    """Experimental stratum, for reporting only."""
    return _identity(name)[0].name


def knowledge() -> dict:
    """P4 signal wiring with the assumptions and provenance of this simulator."""
    card = _base_knowledge()
    card.update(id="thermal_shift", title="多工况合成换热试验台",
                context="周期末判断差温正偏。设备零点、周期零点、噪声和冷却负荷有差异。"
                        "每个周期只开泵一次，前五个运行采样点无故障注入。",
                split="按设备隔离，周期内计算相邻增量。只在训练折内选择结构和拟合健康参考。")
    card["evidence"][0].update(source="examples/mechanism/thermal_shift.py / device",
                               note="仿真器定义的热惯性、测点关系和工况假设仅适用于此实验。")
    card["exclude_fields"].extend(["profile", "seed", "zero", "load"])
    return card


def _intervention(rng, active):
    # The first five active samples are pre-intervention by construction.
    n = len(active)
    affected = rng.permutation(n) < n // 2
    delay = rng.integers(5, 8, size=(n, 1))
    bias = rng.uniform(0.45, 1.05, size=(n, 1))
    gate = affected[:, None] & active & (active.cumsum(axis=1) > delay)
    return affected.astype(np.int64), bias * gate


def device(name: str) -> tuple[np.ndarray, np.ndarray]:
    """Return raw [cycle, second, channel] windows in card order and separate labels."""
    p, seed = _identity(name)
    physical, fault = (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2))
    gain = physical.uniform(*p.gain)
    response = physical.uniform(*p.response)
    inlet_base = physical.uniform(43, 47)
    zero = physical.uniform(-p.zero_limit, p.zero_limit)

    cycles = (32, 1)
    start = physical.integers(1, 3, size=cycles)
    duration = physical.integers(10, 14, size=cycles)
    tick = np.arange(16)
    active = (tick >= start) & (tick < start + duration)
    target = gain * physical.uniform(*p.load, size=cycles) * active
    drop = np.zeros_like(target)
    for t in range(1, drop.shape[1]):
        previous = drop[:, t - 1]
        drop[:, t] = previous + response * (target[:, t] - previous)

    inlet = inlet_base + physical.normal(0, p.inlet_cycle_sd, cycles)
    inlet = inlet + physical.normal(0, p.inlet_ripple_sd, drop.shape)
    measured_in = inlet + physical.normal(0, p.thermometer_sd, drop.shape)
    measured_out = inlet - drop + physical.normal(0, p.thermometer_sd, drop.shape)
    delta = drop + zero + physical.normal(0, p.cycle_zero_sd, cycles)
    delta += physical.normal(0, p.delta_sd, drop.shape)

    labels, bias = _intervention(fault, active)
    x = np.stack((measured_in, measured_out, delta + bias, measured_in, active), axis=-1)
    return x.astype(np.float32), labels
