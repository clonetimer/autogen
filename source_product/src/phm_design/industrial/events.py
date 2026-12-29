"""Score OPEN transitions after replay, using separately supplied event labels.

Truth covers an entire acquisition. Its one-based, inclusive intervals mark
faults. All other windows are treated as fault-free *only if scored*. An
alarm already active at onset gives no credit for detecting the new fault.
"""
from __future__ import annotations

from datetime import timedelta
from statistics import mean

from ..industrial_contracts.contracts import HASH, IDENT, _fingerprint
from .telemetry import MAX_VALUES, MAX_WINDOWS, require, utc


def _intervals(truth, run, n, fit):
    fields = {"physical_id", "session_id", "source_sha256"}
    grid = {"window_samples", "sampling_hz", "window_count"}
    require(isinstance(truth, dict) and set(truth) == fields | grid | {"schema", "events"}
            and truth["schema"] == "phm.autogen.event-truth.v1", "INVALID_EVENT_TRUTH")
    # A byte-identical acquisition can be partitioned into different windows.
    require(type(truth["window_count"]) is int and truth["window_count"] == n
            and type(truth["window_samples"]) is int
            and truth["window_samples"] == fit["policy"]["window_samples"]
            and type(truth["sampling_hz"]) in (int, float)
            and truth["sampling_hz"] == fit["sampling_hz"], "EVENT_GRID_MISMATCH")
    for key in fields:
        pattern = HASH if key == "source_sha256" else IDENT
        require(isinstance(truth[key], str) and pattern.fullmatch(truth[key])
                and truth[key] == run.get(key), "EVENT_RUN_MISMATCH")
    events = truth["events"]
    require(isinstance(events, list) and len(events) <= n, "EVENT_LIST")
    seen = set()
    for event in events:
        require(isinstance(event, dict) and set(event) == {
            "event_id", "first_window", "last_window"}, "EVENT_FIELDS")
        name, first, last = event["event_id"], event["first_window"], event["last_window"]
        require(isinstance(name, str) and IDENT.fullmatch(name)
                and name not in seen, "EVENT_IDENTIFIER")
        seen.add(name)
        require(type(first) is int and type(last) is int
                and 1 <= first <= last <= n, "EVENT_BOUNDS")
    ordered = sorted(events, key=lambda e: e["first_window"])
    require(all(a["last_window"] < b["first_window"] for a, b in zip(ordered, ordered[1:])),
            "OVERLAPPING_EVENTS")
    return ordered


def _timeline(report):
    """Verify the replay clock and reconcile both forms of the transition log."""
    require(isinstance(report, dict) and report.get("schema") == "phm.autogen.industrial-replay.v1"
            and isinstance(report.get("run"), dict) and isinstance(report.get("fit"), dict),
            "INVALID_EVENT_REPLAY")
    fit, windows = report["fit"], report.get("windows")
    require(isinstance(fit.get("design_sha256"), str)
            and HASH.fullmatch(fit["design_sha256"]), "EVENT_DESIGN_SHA256")
    if "calibration" in fit:
        cal = fit["calibration"]
        require(isinstance(cal, dict) and isinstance(cal.get("calibration_sha256"), str)
                and HASH.fullmatch(cal["calibration_sha256"]), "EVENT_CALIBRATION_SHA256")
    n = report.get("window_count")
    require(type(n) is int and 0 < n <= MAX_WINDOWS and isinstance(windows, list)
            and len(windows) == n and isinstance(fit.get("policy"), dict), "EVENT_WINDOW_COUNT")
    width, hz = fit["policy"].get("window_samples"), fit.get("sampling_hz")
    require(type(width) is int and 2 <= width <= 100_000 and n * width <= MAX_VALUES
            and type(hz) in (int, float) and 1e-6 <= hz <= 1e6, "EVENT_CLOCK")
    active = False
    transitions, starts, decisions = [], [], []
    for i, row in enumerate(windows):
        require(isinstance(row, dict) and "event" in row and row.get("state") in
                ("NORMAL", "WATCH", "ALARM", "UNKNOWN"), "EVENT_WINDOW_STATE")
        starts.append(utc(row.get("start_utc")))
        decisions.append(utc(row.get("decision_utc")))
        require(starts[-1] - starts[0] == timedelta(microseconds=round(i * width * 1e6 / hz))
                and decisions[-1] - starts[0] == timedelta(
                    microseconds=round(((i + 1) * width - 1) * 1e6 / hz)), "EVENT_CLOCK")
        # An unavailable decision cannot implicitly clear an existing alarm.
        now = active if row["state"] == "UNKNOWN" else row["state"] == "ALARM"
        expected = None if now == active else ("OPEN" if now else "CLOSE")
        require(row["event"] == expected, "EVENT_TRANSITION")
        if expected:
            transitions.append(dict(window=i + 1, event=expected, decision_utc=row["decision_utc"]))
        active = now
    log = report.get("events")
    require(isinstance(log, list) and log == transitions
            and all(type(e["window"]) is int for e in log)
            and report.get("last_state") == windows[-1]["state"], "EVENT_LOG_MISMATCH")
    return windows, starts, decisions, width / hz


def evaluate_events(report, truth):
    """One match per fault, counting only newly opened alarms inside its interval.

    Seconds measure onset-window start to actual decision. The window count
    and decision-to-decision delay separately describe persistence latency.
    No hit during incomplete coverage is indeterminate, never a certain miss.
    Alarm coverage counts observed ALARM states, including those carried
    into a fault. The coverage denominator includes all labelled windows.
    """
    windows, starts, decisions, seconds = _timeline(report)
    run = report["run"]
    intervals = _intervals(truth, run, len(windows), report["fit"])
    unknown = {i for i, row in enumerate(windows, 1) if row["state"] == "UNKNOWN"}
    opened = {i for i, row in enumerate(windows, 1) if row["event"] == "OPEN"}
    in_alarm = {i for i, row in enumerate(windows, 1) if row["state"] == "ALARM"}
    normal = set(range(1, len(windows) + 1))
    details = []
    for event in intervals:
        first = event["first_window"]
        span = range(first, event["last_window"] + 1)
        normal.difference_update(span)
        alarms = [i for i in span if i in opened]
        unavailable = sum(i in unknown for i in span)
        status = "UNKNOWN" if unavailable else "MISSED"
        delay = windows_late = decision_delay = None
        if alarms:
            status = "DETECTED"
            hit = alarms[0]
            windows_late = hit - first
            delay = (decisions[hit - 1] - starts[first - 1]).total_seconds()
            decision_delay = (decisions[hit - 1] - decisions[first - 1]).total_seconds()
        details.append({
            **event, "status": status, "unknown_windows": unavailable,
            "active_at_onset": first - 1 in in_alarm and first in in_alarm and first not in opened,
            "alarm_windows": sum(i in in_alarm for i in span),
            "first_open_window": alarms[0] if alarms else None,
            "repeat_open_windows": alarms[1:], "delay_windows": windows_late,
            "delay_seconds": delay, "decision_delay_seconds": decision_delay,
        })

    hits = [e for e in details if e["status"] == "DETECTED"]
    missed = sum(e["status"] == "MISSED" for e in details)
    scored = len(hits) + missed
    false = sorted(opened & normal)
    exposure = len(normal - unknown) * seconds
    return {
        "schema": "phm.autogen.event-evaluation.v1",
        "physical_id": run["physical_id"], "session_id": run["session_id"],
        "source_sha256": run["source_sha256"], "truth_sha256": _fingerprint(truth),
        "design_sha256": report["fit"]["design_sha256"],
        "calibration_sha256": report["fit"].get("calibration", {}).get("calibration_sha256"),
        "event_count": len(details), "detected_events": len(hits),
        "missed_events": missed, "unknown_events": len(details) - scored,
        "events_active_at_onset": sum(e["active_at_onset"] for e in details),
        "alarm_fault_windows": sum(e["alarm_windows"] for e in details),
        "total_fault_windows": len(windows) - len(normal),
        "event_recall": len(hits) / len(details) if details else None,
        "event_recall_on_scored": len(hits) / scored if scored else None,
        "mean_delay_windows": mean(e["delay_windows"] for e in hits) if hits else None,
        "mean_delay_seconds": mean(e["delay_seconds"] for e in hits) if hits else None,
        "window_samples": truth["window_samples"], "sampling_hz": truth["sampling_hz"],
        "window_count": len(windows), "unknown_windows": len(unknown),
        "unknown_normal_windows": len(normal & unknown), "scored_normal_seconds": exposure,
        "false_alarm_windows": false, "false_alarms": len(false),
        "false_alarms_per_hour": 3600 * len(false) / exposure if exposure else None,
        "events": details, "production_approved": False,
    }
