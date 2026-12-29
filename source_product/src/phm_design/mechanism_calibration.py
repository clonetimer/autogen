"""TRAIN-only health reference for completed P5 thermal cycles.

Channels are T_in, T_out, delta, backup, run in that order. The first four
running samples must precede the intervention. Removing a constant offset can
also suppress a genuine bias that is already present at startup.
"""
from __future__ import annotations

from hashlib import sha256
import math

import numpy as np
import torch

from .io import digest


_SCHEMA = "phm.autogen.thermal-reference.v1"
_PREFIX = 4
_FLOOR_K = .05
_SEED = 5107
_DRAWS = 2000


def _corrected(x):
    if (not isinstance(x, torch.Tensor) or x.dtype != torch.float32
            or x.ndim != 3 or x.shape[1:] != (16, 5) or not len(x)
            or not torch.isfinite(x).all()):
        raise ValueError("INVALID_THERMAL_WINDOW")
    run = x[..., 4]
    on = run == 1
    count = on.sum(1)
    starts = on[:, 0].long() + (~on[:, :-1] & on[:, 1:]).sum(1)
    if ((~on & (run != 0)).any() or (starts != 1).any()
            or (count < 10).any() or (count > 13).any()):
        raise ValueError("INVALID_PUMP_SEGMENT")
    # Match the arithmetic of the reference fit and avoid float32 overflow
    # when subtracting raw temperatures and estimating the cycle zero.
    span = x[..., 0].double() - x[..., 1].double()
    residual = x[..., 2].double() - span
    early = on & (on.cumsum(dim=1) <= _PREFIX)
    zero = torch.where(early, residual, 0.).sum(1, keepdim=True) / _PREFIX
    return on, early, span, residual - zero


def tail_means(x: torch.Tensor) -> torch.Tensor:
    """One corrected mean per cycle, in K, over running samples after the prefix."""
    on, early, _, corrected = _corrected(x)
    tail = on & ~early
    return torch.where(tail, corrected, 0.).sum(1) / tail.sum(1)


def _interval(values):
    return np.quantile(values, [.025, .975]).tolist()


def _group_interval(samples):
    """Resample devices intact. Each drawn device contributes all healthy cycles."""
    rng = np.random.default_rng(_SEED)
    picks = rng.integers(len(samples), size=(_DRAWS, len(samples)))
    medians = [np.median(np.concatenate([samples[i] for i in draw])) for draw in picks]
    return _interval(medians)


def fit_reference(groups: dict[str, tuple[np.ndarray, np.ndarray]]) -> dict:
    """Fit a descriptive health distribution on the caller's TRAIN fold.

    The caller checks source identities and split membership. Record indices
    are zero-based within each device. The empirical interval describes
    healthy cycle means. The device bootstrap describes median uncertainty
    on this cohort only and provides no coverage guarantee on new equipment.
    """
    if (not isinstance(groups, dict) or len(groups) < 2
            or not all(isinstance(k, str) and k.strip() for k in groups)):
        raise ValueError("MULTIPLE_TRAIN_DEVICES_REQUIRED")
    devices, samples, points = {}, [], []
    for name in sorted(groups):
        group = groups[name]
        if not isinstance(group, tuple) or len(group) != 2:
            raise ValueError("INVALID_TRAIN_GROUP")
        x, y = group
        if (not isinstance(x, np.ndarray) or x.ndim != 3 or x.dtype != np.float32
                or not isinstance(y, np.ndarray) or y.shape != (len(x),)
                or y.dtype.kind not in "iu" or not np.isin(y, [0, 1]).all()):
            raise ValueError("INVALID_TRAIN_GROUP")
        indices = np.flatnonzero(y == 0)
        if len(indices) < 8:
            raise ValueError("INSUFFICIENT_HEALTHY_CYCLES")
        on, early, _, corrected = _corrected(torch.from_numpy(x[indices]))
        records = []
        for i, cycle, tail in zip(indices, corrected, on & ~early):
            values = cycle[tail].numpy()
            points.append(values)
            records.append(dict(cycle_index=int(i), tail_mean_k=float(values.mean()),
                                sha256=sha256(x[i].astype("<f4", copy=False).tobytes()).hexdigest()))
        devices[name] = records
        samples.append(np.array([r["tail_mean_k"] for r in records]))

    means = np.concatenate(samples)
    pooled = np.concatenate(points)
    mad = np.median(np.abs(pooled - np.median(pooled)))
    reference = dict(
        schema=_SCHEMA, data_role="TRAIN", devices=devices, healthy_cycles=len(means),
        prefix_samples=_PREFIX, median_k=float(np.median(means)),
        reference_interval_95_k=_interval(means), median_ci_95_k=_group_interval(samples),
        bootstrap=dict(seed=_SEED, draws=_DRAWS, unit="device", descriptive=True),
        scale_k=max(_FLOOR_K, float(1.4826 * mad)),
    )
    return {**reference, "reference_sha256": digest(reference)}


def calibrate(x: torch.Tensor, reference: dict) -> torch.Tensor:
    """Transform running delta readings using no other window at inference.

    The dimensionless corrected residual is expressed on a fixed 1 K scale.
    Keep the original readings for physical audits. The digest detects
    accidental changes only. Use a separately pinned manifest for replay.
    """
    if not isinstance(reference, dict):
        raise ValueError("INVALID_CALIBRATION_REFERENCE")
    body = {k: v for k, v in reference.items() if k != "reference_sha256"}
    median, scale = body.get("median_k"), body.get("scale_k")
    if (body.get("schema") != _SCHEMA or body.get("data_role") != "TRAIN"
            or body.get("prefix_samples") != _PREFIX
            or not all(type(v) in (int, float) and math.isfinite(v) for v in (median, scale))
            or scale < _FLOOR_K or reference.get("reference_sha256") != digest(body)):
        raise ValueError("INVALID_CALIBRATION_REFERENCE")
    on, _, span, corrected = _corrected(x)
    out = x.clone()
    out[..., 2] = torch.where(on, span + (corrected - median) / scale, x[..., 2])
    if not torch.isfinite(out).all():
        raise ValueError("NONFINITE_CALIBRATED_READING")
    return out
