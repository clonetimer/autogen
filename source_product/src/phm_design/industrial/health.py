"""Interpretable deviation from a healthy reference and causal alarm persistence."""
from __future__ import annotations

from dataclasses import dataclass
import math
from statistics import median

from ..industrial_contracts import ContractRejected
from ..industrial_contracts.contracts import FORBIDDEN_INPUT, IDENT
from ..industrial_contracts.pipeline_design import fit_preprocessor


def _finite(value, lower=-1e12):
    return type(value) in (int, float) and lower <= value <= 1e12


def validate_floors(scale_floor, channels):
    if (not isinstance(scale_floor, dict) or not scale_floor
            or set(scale_floor) != set(channels)
            or not all(isinstance(k, str) and IDENT.fullmatch(k)
                       and k.lower() not in FORBIDDEN_INPUT and _finite(v, 1e-8)
                       for k, v in scale_floor.items())):
        raise ContractRejected("PHM_INVALID_CHANNEL_SCALE_FLOOR")


def _check_row(row, columns):
    if (not isinstance(row, dict) or set(row) != set(columns)
            or not all(map(_finite, row.values()))):
        raise ContractRejected("PHM_BAD_FEATURE_ROW")


def fit_reference(rows, scale_floor):
    """Caller supplies confirmed healthy features for exactly one context."""
    if not isinstance(rows, (list, tuple)) or len(rows) < 3:
        raise ContractRejected("PHM_AT_LEAST_THREE_HEALTHY_RECORDS_REQUIRED")
    if not isinstance(rows[0], dict):
        raise ContractRejected("PHM_BAD_FEATURE_ROW")
    validate_floors(scale_floor, rows[0])
    columns = list(rows[0])
    for row in rows:
        _check_row(row, columns)
    state = fit_preprocessor("robust_scale", columns,
                             [[row[c] for c in columns] for row in rows])
    return {
        "n": len(rows),
        "center": dict(zip(columns, state["location"])),
        "scale": {c: max(scale_floor[c], scale)
                  for c, scale in zip(columns, state["scale"])},
    }


def score_health(reference, row):
    """A bounded similarity to TRAIN, not a life fraction or probability."""
    _check_row(row, reference["center"])
    z = {c: (row[c] - center) / reference["scale"][c]
         for c, center in reference["center"].items()}
    peak = max(map(abs, z.values()))
    return {"peak_z": peak, "channel_z": z,
            "health_index": 1.0 / (1.0 + (peak / 3.0) ** 2)}


@dataclass
class Alarm:
    """One instance per uninterrupted run. No future sample informs a decision."""
    policy: dict
    active: bool = False
    high_count: int = 0
    low_count: int = 0

    def update(self, peak):
        return self.advance(peak >= self.policy["alarm_z"], peak >= self.policy["warning_z"],
                            peak <= self.policy["clear_z"])

    def advance(self, high, watch, clear):
        self.high_count = self.high_count + 1 if high else 0
        self.low_count = self.low_count + 1 if clear else 0
        event = None
        if not self.active and self.high_count >= self.policy["raise_windows"]:
            self.active, event = True, "OPEN"
        elif self.active and self.low_count >= self.policy["clear_windows"]:
            self.active, event = False, "CLOSE"
        if self.active:
            return "ALARM", event
        return ("WATCH" if watch else "NORMAL"), event


def extract_features(values, channels, statistics):
    """One statistic per channel. Compute RMS before aggregation of signed signals."""
    features = {}
    for name, column in zip(channels, zip(*values, strict=True), strict=True):
        kind = statistics[name]
        if kind == "rms":
            value = math.sqrt(math.fsum(x*x for x in column)/len(column))
        elif kind == "mean":
            value = math.fsum(column)/len(column)
        elif kind == "median":
            value = median(column)
        else:
            raise ContractRejected("PHM_UNKNOWN_WINDOW_STATISTIC")
        features[name] = value
    return features
