"""Read exact, hash-bound windows without accepting target fields or path maps."""
from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
import hashlib
import io
import math
from pathlib import Path
import re

from ..industrial_contracts import ContractRejected
from ..industrial_contracts.contracts import FORBIDDEN_INPUT, HASH, IDENT, _utc, _fingerprint
from .health import extract_features, validate_floors
from .localization import validate_signatures

MAX_BYTES = 32 * 1024 * 1024
MAX_VALUES = 2_000_000
MAX_WINDOWS = 10_000
STAMP = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]{1,6})?Z")
NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[Ee][+-]?[0-9]+)?")
RESERVED = FORBIDDEN_INPUT | {
    "record_id", "source_sha256", "sample_id", "equipment_id", "asset_id",
    "fault_id", "fault", "target", "rul", "remaining_useful_life", "health_index",
    "failure", "severity", "fault_type", "is_fault", "anomaly", "prediction",
}


def require(condition, reason):
    if not condition:
        raise ContractRejected("PHM_" + reason)


def utc(stamp):
    require(isinstance(stamp, str) and STAMP.fullmatch(stamp), "INVALID_UTC")
    return _utc(stamp, "telemetry")


def validate_monitor(equipment, trial, policy):
    """The R93 cards have already passed compile_source_plan."""
    require(isinstance(policy, dict) and set(policy) == {
        "schema", "window_samples", "statistics", "scale_floor", "warning_z",
        "alarm_z", "clear_z", "raise_windows", "clear_windows", "signatures",
    } and policy["schema"] == "phm.autogen.monitor.v1", "INVALID_MONITOR")
    if trial["validation_target"] == "unseen_environment":
        require(trial["task_type"] == "classification"
                and trial["candidate_families"] != ["statistical"],
                "UNSEEN_ENVIRONMENT_NEEDS_SUPERVISED_CLASSIFIER")
    channels = trial["input_channels"]
    fields = [equipment["time_field"], *channels]
    names = {name.lower() for name in fields}
    require(len(names) == len(fields) and names.isdisjoint(RESERVED),
            "AMBIGUOUS_OR_PROTECTED_FIELD")
    sensors = {s["name"]: s for s in equipment["channels"]}
    rates = {sensors[c]["sampling_hz"] for c in channels}
    require(len(rates) == 1 and None not in rates and 1e-6 <= min(rates) <= 1e6,
            "SYNCHRONIZED_SAMPLING_HZ_REQUIRED")
    width = policy["window_samples"]
    require(type(width) is int and 2 <= width <= 100_000
            and len(channels) <= 128 and width * len(channels) <= MAX_VALUES,
            "WINDOW_SIZE")
    require(all(type(policy[k]) is int and 1 <= policy[k] <= 10_000
                for k in ("raise_windows", "clear_windows")), "PERSISTENCE")
    clear, warn, alarm = (policy[k] for k in ("clear_z", "warning_z", "alarm_z"))
    require(all(type(x) in (float, int) for x in (clear, warn, alarm))
            and 0 <= clear < warn < alarm <= 1e8, "THRESHOLD_ORDER")
    stats = policy["statistics"]
    require(isinstance(stats, dict) and set(stats) == set(channels)
            and all(k in ("rms", "mean", "median") for k in stats.values()),
            "CHANNEL_STATISTICS")
    validate_floors(policy["scale_floor"], channels)
    validate_signatures(policy["signatures"], channels)
    require(len(policy["signatures"]) <= 128, "SIGNATURE_BUDGET")
    return min(rates), {c: sensors[c]["unit"] for c in channels}


@dataclass(frozen=True)
class Window:
    start: datetime
    last: datetime
    values: list
    features: dict

    @property
    def signal_sha256(self):
        # Bind the normalized clock and values as well as the byte-level digest.
        # Equivalent CSV encodings must not appear as independent measurements.
        return _fingerprint([self.start.isoformat(), self.values])


def check_run_card(card, equipment, units):
    require(isinstance(card, dict) and set(card) == {
        "schema", "equipment_id", "physical_id", "session_id", "environment_id",
        "units", "source_sha256",
    } and card["schema"] == "phm.autogen.run.v1", "INVALID_RUN_CARD")
    require(card["equipment_id"] == equipment["equipment_id"]
            and card["units"] == units, "EQUIPMENT_OR_UNIT_MISMATCH")
    for key in ("session_id", "physical_id", "environment_id"):
        require(isinstance(card[key], str) and IDENT.fullmatch(card[key]), "RUN_IDENTIFIER")
    require(isinstance(card["source_sha256"], str)
            and HASH.fullmatch(card["source_sha256"]), "RUN_SHA256")


def _read(path, expected_sha):
    path = Path(path)
    require(not path.is_symlink() and path.is_file(), "REGULAR_CSV_REQUIRED")
    with path.open("rb") as stream:
        raw = stream.read(MAX_BYTES + 1)
    require(0 < len(raw) <= MAX_BYTES, "CSV_SIZE")
    require(hashlib.sha256(raw).hexdigest() == expected_sha, "CSV_SHA256_MISMATCH")
    return raw


def read_windows(path, card, *, time_field, channels, policy, hz, single):
    """Parse the same bytes that were hashed. Windows never cross a file boundary."""
    raw = _read(path, card["source_sha256"])
    n = policy["window_samples"]
    windows, values = [], []
    # Also bound report size for tiny, wide or rule-heavy windows.
    evidence_width = len(channels) + sum(len(s["requires"]) for s in policy["signatures"])
    limit = 1 if single else min(MAX_WINDOWS, MAX_VALUES // (8 * evidence_width))
    first = None
    try:
        rows = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
        require(next(rows, None) == [time_field, *channels], "CSV_HEADER_OR_TARGET_LEAK")
        for i, row in enumerate(rows):
            require((i + 1) * len(channels) <= MAX_VALUES
                    and i < limit * n, "CSV_TOO_MANY_ROWS")
            require(len(row) == len(channels) + 1, "CSV_ROW_WIDTH")
            instant = utc(row[0])
            if first is None:
                first = instant
            require(instant - first == timedelta(microseconds=round(i * 1e6 / hz)),
                    "TIMESTAMP_GAP_OR_ORDER")
            require(all(NUMBER.fullmatch(x) for x in row[1:]), "SENSOR_NUMBER_REQUIRED")
            vector = [float(v) for v in row[1:]]
            require(all(math.isfinite(v) and abs(v) <= 1e12 for v in vector),
                    "SENSOR_OUT_OF_RANGE")
            if not values:
                start = instant
            values.append([v or 0.0 for v in vector])  # Canonicalize signed zero.
            if len(values) == n:
                features = extract_features(values, channels, policy["statistics"])
                windows.append(Window(start, instant, values, features))
                values = []
    except (csv.Error, UnicodeError, OverflowError) as exc:
        raise ContractRejected("PHM_INVALID_CSV") from exc
    require(windows and not values, "EMPTY_OR_PARTIAL_WINDOW")
    if single:
        require(first == utc(card["start_utc"]) and
                utc(card["end_utc"]) - first == timedelta(microseconds=round(n * 1e6 / hz)),
                "RECORD_TIME_MISMATCH")
    return windows


def load_records(directory, records, **params):
    """One R93 recording is one model observation, never a new physical device."""
    require(len(records) <= MAX_WINDOWS and len(records) * params["policy"]["window_samples"] *
            len(params["channels"]) <= MAX_VALUES, "DATASET_SIZE")
    require(len({r["source_sha256"] for r in records}) == len(records),
            "DUPLICATE_RECORD_BYTES")
    intervals = defaultdict(list)
    for record in records:
        intervals[record["physical_id"]].append(
            (utc(record["start_utc"]), utc(record["end_utc"])))
    for timeline in intervals.values():
        timeline.sort()
        require(all(a[1] <= b[0] for a, b in zip(timeline, timeline[1:])),
                "OVERLAPPING_RECORDS")
    result = {}
    for record in records:
        rid = record["record_id"]  # R93 identifiers exclude path separators.
        require(IDENT.fullmatch(rid), "RECORD_IDENTIFIER")
        path = Path(directory) / (rid + ".csv")
        try:
            result[rid], = read_windows(path, record, single=True, **params)
        except ContractRejected as exc:
            raise ContractRejected(f"{exc} [{rid}]") from exc
    require(len({w.signal_sha256 for w in result.values()}) == len(result),
            "DUPLICATE_NORMALIZED_SIGNAL")
    return result
