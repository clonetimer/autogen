"""One-to-one detection, unscored exposure and event truth isolation."""
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import json

import pytest

from examples.industrial_phm.make_example import make_example
from phm_design.industrial import fit_project
from phm_design.industrial.events import evaluate_events
from phm_design.industrial_contracts import ContractRejected
from phm_design.industrial_contracts.json_io import read_json


def _truth(report, *spans):
    run = report["run"]
    return dict(schema="phm.autogen.event-truth.v1", physical_id=run["physical_id"],
                session_id=run["session_id"], source_sha256=run["source_sha256"],
                window_samples=report["fit"]["policy"]["window_samples"],
                window_count=report["window_count"], sampling_hz=report["fit"]["sampling_hz"],
                events=[dict(event_id=f"e{i}", first_window=start, last_window=end)
                        for i, (start, end) in enumerate(spans)])


def _report(symbols, hz=1.0):
    def stamp(i):
        t = datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(microseconds=round(i * 1e6 / hz))
        return t.isoformat().replace("+00:00", "Z")

    rows, events = [], []
    for i, symbol in enumerate(symbols):
        state, event = {"+": ("ALARM", "OPEN"), "-": ("NORMAL", "CLOSE"),
                        "A": ("ALARM", None), "?": ("UNKNOWN", None),
                        ".": ("NORMAL", None), "w": ("WATCH", None)}[symbol]
        decision = stamp(2*i + 1)
        rows.append(dict(state=state, event=event, start_utc=stamp(2*i), decision_utc=decision))
        if event:
            events.append(dict(window=i+1, decision_utc=decision, event=event))
    return dict(schema="phm.autogen.industrial-replay.v1", windows=rows, events=events,
                window_count=len(rows), last_state=rows[-1]["state"],
                run=dict(physical_id="pump", session_id="run_a", source_sha256="a"*64),
                fit=dict(design_sha256="b"*64, sampling_hz=hz, policy=dict(window_samples=2)))


def test_grade_legacy_replay_without_touching_inputs(tmp_path):
    root = tmp_path / "pump"
    make_example(root, "pump")
    trial = read_json(root / "trial.json")
    trial["candidate_families"] = ["statistical"]
    (root / "trial.json").write_text(json.dumps(trial), encoding="utf-8")
    report = fit_project(root).replay(read_json(root / "run.json"), root / "observations.csv")
    truth = _truth(report, (6, 8))
    original = deepcopy((report, truth))
    result = evaluate_events(report, truth)
    assert original == (report, truth)
    assert result["event_count"] == result["detected_events"] == result["event_recall"] == 1
    assert result["events"][0]["first_open_window"] == 7
    assert result["events"][0]["decision_delay_seconds"] == 8
    assert result["mean_delay_seconds"] == 15 and result["mean_delay_windows"] == 1
    assert result["false_alarms"] == 0 and result["scored_normal_seconds"] == 56
    assert result["design_sha256"] == report["fit"]["design_sha256"]
    assert not result["production_approved"]
    json.dumps(result, allow_nan=False)


def test_prior_alarm_cannot_cover_another_fault_reopens_not_false():
    report = _report("+AA-+A-+A-+A")
    result = evaluate_events(report, _truth(report, (9, 10), (2, 3), (5, 8)))
    assert [r["status"] for r in result["events"]] == ["MISSED", "DETECTED", "MISSED"]
    assert result["events"][1]["repeat_open_windows"] == [8]
    assert result["events"][1]["delay_windows"] == 0
    assert result["false_alarm_windows"] == [1, 11]
    assert result["false_alarms"] == 2 and result["scored_normal_seconds"] == 8
    assert result["false_alarms_per_hour"] == 900
    assert result["event_recall"] == pytest.approx(1 / 3)
    assert [r["active_at_onset"] for r in result["events"]] == [True, False, True]
    assert [r["alarm_windows"] for r in result["events"]] == [2, 3, 1]
    assert result["events_active_at_onset"] == 2
    assert result["alarm_fault_windows"] == 6 and result["total_fault_windows"] == 8


def test_unknown_time_excluded_and_unscored_events_kept_in_overall_denominator():
    report = _report("??.w?+?A-.w?")
    result = evaluate_events(report, _truth(report, (2, 3), (4, 4), (5, 7)))
    assert result["unknown_windows"] == 5 and result["unknown_normal_windows"] == 2
    assert result["event_count"] == 3
    assert result["unknown_events"] == result["detected_events"] == result["missed_events"] == 1
    assert result["scored_normal_seconds"] == 8
    assert result["events"][0]["status"] == "UNKNOWN"
    assert result["events"][2]["unknown_windows"] == 2
    assert result["event_recall_on_scored"] == .5
    assert result["event_recall"] == pytest.approx(1/3)


def test_null_denominators():
    report = _report("???")
    result = evaluate_events(report, _truth(report))
    assert result["event_recall"] is result["event_recall_on_scored"] is None
    assert result["false_alarms_per_hour"] is result["mean_delay_seconds"] is None
    assert result["scored_normal_seconds"] == 0
    assert result["events_active_at_onset"] == result["alarm_fault_windows"] == result["total_fault_windows"] == 0
    whole = evaluate_events(report, _truth(report, (1, 3)))
    assert whole["event_recall"] == 0 and whole["event_recall_on_scored"] is None
    assert whole["unknown_events"] == 1 and whole["missed_events"] == 0


def test_fractional_sampling_does_not_accumulate_clock_roundoff():
    report = _report("..+A", hz=3.0)
    result = evaluate_events(report, _truth(report, (2, 3)))
    assert result["mean_delay_seconds"] == 1.0
    assert result["scored_normal_seconds"] == pytest.approx(4 / 3)


@pytest.mark.parametrize("span", [(True, 1), (0, 1), (1, 5), (2, 1), (1.0, 2), ("1", 3)])
def test_refuse_out_of_bounds_or_noninteger(span):
    report = _report("....")
    with pytest.raises(ContractRejected, match="BOUNDS"):
        evaluate_events(report, _truth(report, span))


@pytest.mark.parametrize("change", [
    lambda t: t.update(schema="v2"),
    lambda t: t.update(window_count=8),
    lambda t: t.update(window_samples=4),
    lambda t: t.update(sampling_hz=2),
    lambda t: t.update(sampling_hz=True),
    lambda t: t.pop("window_samples"),
    lambda t: t.update(session_id="run_b"),
    lambda t: t.update(source_sha256="f"*64),
    lambda t: t.update(physical_id="motor"),
    lambda t: t.update(signals=[]),
    lambda t: t["events"][0].update(target="fault"),
    lambda t: t["events"][0].update(event_id="e1"),
    lambda t: t["events"][0].update(last_window=3),
])
def test_refuse_unbound_or_ambiguous_truth(change):
    report = _report("....")
    truth = _truth(report, (1, 2), (3, 4))
    change(truth)
    with pytest.raises(ContractRejected):
        evaluate_events(report, truth)


@pytest.mark.parametrize("change", [
    lambda r: r["fit"].update(design_sha256=float("nan")),
    lambda r: r["fit"].update(calibration={"calibration_sha256": "broken"}),
    lambda r: r.update(window_count=1),
    lambda r: r.update(last_state="ALARM"),
    lambda r: r["fit"].update(sampling_hz=float("nan")),
    lambda r: r["windows"][0].update(state="UNKNOWN"),
    lambda r: r["windows"][1].update(event="OPEN"),
    lambda r: r["windows"][1].update(start_utc=r["windows"][0]["start_utc"]),
    lambda r: r["events"][0].update(window=True),
    lambda r: r["events"].pop(),
])
def test_reject_tampered_event_log_and_clock(change):
    report = _report("+A-")
    change(report)
    with pytest.raises(ContractRejected):
        evaluate_events(report, _truth(report, (1, 3)))


def test_receipt_binds_design_calibration_and_truth():
    report = _report(".+A-")
    truth = _truth(report, (1, 3))
    base = evaluate_events(report, truth)
    assert base["calibration_sha256"] is None
    report["fit"]["calibration"] = {"calibration_sha256": "c"*64}
    calibrated = evaluate_events(report, truth)
    assert calibrated["design_sha256"] == base["design_sha256"] == "b"*64
    assert calibrated["calibration_sha256"] == "c"*64
    assert base["truth_sha256"] == calibrated["truth_sha256"]
    truth["events"][0]["first_window"] = 2
    assert evaluate_events(report, truth)["truth_sha256"] != base["truth_sha256"]


@pytest.mark.parametrize(("symbols", "span", "carried", "count", "status"), [
    ("+", (1, 1), False, 1, "DETECTED"),  # No window before acquisition.
    ("+A", (2, 2), True, 1, "MISSED"),     # Active through the last window.
    ("+-", (2, 2), False, 0, "MISSED"),    # Closed at fault onset.
    ("+A-+", (2, 4), True, 2, "DETECTED"),  # Later new OPEN counts.
    ("+?A", (2, 3), False, 1, "UNKNOWN"),  # Unavailable at onset.
    ("+?A", (3, 3), False, 1, "MISSED"),   # Unavailable before onset.
    ("+A?A", (2, 4), True, 2, "UNKNOWN"),  # Unknown is never counted as ALARM.
])
def test_alarm_coverage_is_independent_of_open_matching(symbols, span, carried, count, status):
    report = _report(symbols)
    result = evaluate_events(report, _truth(report, span))
    event, = result["events"]
    assert event["active_at_onset"] is carried
    assert event["alarm_windows"] == result["alarm_fault_windows"] == count
    assert event["status"] == status
    assert result["events_active_at_onset"] == int(carried)
    assert result["total_fault_windows"] == span[1] - span[0] + 1
