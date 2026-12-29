"""Explicit, non-validation inference on a known asset's later acquisition."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from datetime import timedelta
from itertools import chain

from ..industrial_contracts.contracts import HASH, IDENT, _fingerprint
from .telemetry import check_run_card, read_windows, require, utc
from .workflow import _stamp


def _history_boundary(monitor, run, excluded_records):
    asset = run["physical_id"]
    require(any(r["physical_id"] == asset and r["environment_id"] == run["environment_id"]
                for r in monitor._train["records"]), "FUTURE_UNKNOWN_TRAIN_DEVICE_OR_CONTEXT")
    require(isinstance(excluded_records, Iterable)
            and not isinstance(excluded_records, (str, bytes, Mapping)), "FUTURE_HISTORY")
    latest = None
    for row in chain(monitor._protected["records"], excluded_records):
        require(isinstance(row, Mapping)
                and all(isinstance(row.get(k), str) and IDENT.fullmatch(row[k])
                        for k in ("physical_id", "session_id"))
                and isinstance(row.get("source_sha256"), str)
                and HASH.fullmatch(row["source_sha256"]), "FUTURE_HISTORY_RECORD")
        start, end = utc(row.get("start_utc")), utc(row.get("end_utc"))
        require(start < end, "FUTURE_HISTORY_INTERVAL")
        require(row["source_sha256"] != run["source_sha256"], "FUTURE_BYTES_REUSED")
        if row["physical_id"] == asset:
            require(row["session_id"] != run["session_id"], "FUTURE_SESSION_REUSED")
            if latest is None or end > latest:
                latest = end
    # TRAIN is always a subset of the protected records.
    require(latest is not None, "FUTURE_MISSING_HISTORY")
    return latest


def replay_future(monitor, run, observations, *, embargo_seconds,
                  excluded_records=(), excluded_signals=()):
    """Replay a known TRAIN device without relaxing the usual holdout protocol.

    Include prior records and their normalized window digests for additional
    history outside the fitted TRAIN and CALIBRATION cards. Session identifiers
    and time limits are device-wide. Signal reuse is checked across devices.
    """
    check_run_card(run, monitor._equipment, monitor._units)
    require(type(embargo_seconds) is int and embargo_seconds > 0
            and embargo_seconds >= monitor._train["split_protocol"]["embargo_seconds"],
            "FUTURE_INVALID_EMBARGO")
    end = _history_boundary(monitor, run, excluded_records)
    require(isinstance(excluded_signals, Iterable)
            and not isinstance(excluded_signals, (str, bytes, Mapping)), "FUTURE_HISTORY_SIGNALS")
    protected = monitor._protected_signals.copy()
    for digest in excluded_signals:
        require(isinstance(digest, str) and HASH.fullmatch(digest), "FUTURE_HISTORY_SIGNALS")
        protected.add(digest)
    windows = read_windows(observations, run, single=False, **monitor._params)
    require(protected.isdisjoint(w.signal_sha256 for w in windows), "FUTURE_SIGNAL_REUSED")
    if auxiliary := getattr(monitor, "_auxiliary_waves", None):
        require(auxiliary.isdisjoint(_fingerprint(w.values) for w in windows),
                "UNLABELED_WAVEFORM_REUSED")
    # Compare whole seconds exactly and avoid timedelta overflow on hostile input.
    gap = windows[0].start - end
    require(gap.days * 86400 + gap.seconds >= embargo_seconds, "FUTURE_EMBARGO_OR_TIME_REWIND")
    report = monitor._replay_report(run, windows)
    report.update(
        scope="KNOWN_DEVICE_FUTURE_ONLY", independent_validation=False,
        future_boundary={
            "last_protected_end_utc": _stamp(end),
            "embargo_seconds": embargo_seconds,
            "earliest_start_utc": _stamp(end + timedelta(seconds=embargo_seconds)),
            "observed_start_utc": _stamp(windows[0].start),
        },
    )
    return report
