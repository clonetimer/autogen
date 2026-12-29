"""Optional covariance-aware, healthy-reference scoring via torch_like."""

from __future__ import annotations

from math import isfinite

from ..industrial_contracts import ContractRejected
from ..industrial_contracts.contracts import FORBIDDEN_INPUT, IDENT


def _check_windows(windows, width):
    # SignalBatch coerces strings and booleans to floats. Screen the original
    # measurements before that conversion, including mixed-type channels.
    if not isinstance(windows, (list, tuple)) or not windows:
        raise ContractRejected("HEALTH_EMPTY_BATCH")
    length = None
    for window in windows:
        if not isinstance(window, (list, tuple)) or not window:
            raise ContractRejected("HEALTH_WINDOW_REQUIRED")
        if length is None:
            length = len(window)
        if len(window) != length:
            raise ContractRejected("HEALTH_WINDOW_LENGTH_MISMATCH")
        for row in window:
            if not isinstance(row, (list, tuple)) or len(row) != width:
                raise ContractRejected("HEALTH_CHANNEL_COUNT_MISMATCH")
            if any(type(x) not in (int, float) or not -1e12 <= x <= 1e12 for x in row):
                raise ContractRejected("HEALTH_INVALID_MEASUREMENT")
    return length


def _validate(reference_windows, channels, units, sampling_hz):
    if type(sampling_hz) not in (int, float) or not 0 < sampling_hz <= 1e8:
        raise ContractRejected("HEALTH_VALID_SAMPLING_HZ_REQUIRED")
    for fields in (channels, units):
        if not isinstance(fields, (list, tuple)) or not fields or any(
            not isinstance(x, str) or not x.strip() for x in fields
        ):
            raise ContractRejected("HEALTH_CHANNEL_METADATA_REQUIRED")
    if len(channels) != len(units) or len(set(channels)) != len(channels):
        raise ContractRejected("HEALTH_CHANNEL_METADATA_MISMATCH")
    if any(not IDENT.fullmatch(name) or name.lower() in FORBIDDEN_INPUT for name in channels):
        raise ContractRejected("HEALTH_PROTECTED_CHANNEL")
    length = _check_windows(reference_windows, len(channels))
    if length * len(reference_windows) < 2:
        raise ContractRejected("HEALTH_INSUFFICIENT_REFERENCE")
    return length


def fit_native_reference(reference_windows, *, channels, units, sampling_hz):
    """Fit once per context. Only a query scorer escapes the training boundary."""
    length = _validate(reference_windows, channels, units, sampling_hz)
    width = len(channels)
    try:
        from torch_like.diagnostics import MahalanobisHealthIndex, SignalBatch
    except (ImportError, OSError, RuntimeError) as exc:
        raise ContractRejected("HEALTH_TORCH_LIKE_DIAGNOSTICS_UNAVAILABLE") from exc

    metadata = dict(sample_rate_hz=sampling_hz, channel_names=tuple(channels), units=tuple(units))
    try:
        model = MahalanobisHealthIndex().fit(SignalBatch(reference_windows, **metadata))
    except (AttributeError, ArithmeticError, RuntimeError, TypeError, ValueError) as exc:
        raise ContractRejected("HEALTH_TORCH_LIKE_FIT_FAILED") from exc

    def score(windows):
        if _check_windows(windows, width) != length:
            raise ContractRejected("HEALTH_WINDOW_LENGTH_MISMATCH")
        try:
            query = SignalBatch(windows, **metadata)
            deviations = model.deviation(query)
            indices = model.score(query).values
        except (AttributeError, ArithmeticError, RuntimeError, TypeError, ValueError) as exc:
            raise ContractRejected("HEALTH_TORCH_LIKE_SCORING_FAILED") from exc
        return _scores(deviations, indices, len(windows))
    return score


def native_health(reference_windows, windows, *, channels, units, sampling_hz=None):
    """Score a checked [window, time, channel] batch against a healthy TRAIN reference."""
    length = _validate(reference_windows, channels, units, sampling_hz)
    if _check_windows(windows, len(channels)) != length:
        raise ContractRejected("HEALTH_WINDOW_LENGTH_MISMATCH")
    return fit_native_reference(reference_windows, channels=channels, units=units,
                                sampling_hz=sampling_hz)(windows)


def _scores(deviations, indices, count):
    if any(getattr(vector, "shape", None) != (count,) for vector in (deviations, indices)):
        raise ContractRejected("HEALTH_INVALID_OUTPUT_SHAPE")
    try:
        scores = [{"deviation": float(d), "health_index": float(i)}
                  for d, i in zip(deviations, indices, strict=True)]
    except (TypeError, ValueError, OverflowError) as exc:
        raise ContractRejected("HEALTH_INVALID_PROVIDER_SCORE") from exc
    if any(not isfinite(row["deviation"]) or row["deviation"] < 0
           or not 0 <= row["health_index"] <= 1 for row in scores):
        raise ContractRejected("HEALTH_INVALID_PROVIDER_SCORE")
    return scores
