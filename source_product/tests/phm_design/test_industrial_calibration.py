"""Calibration is a separate, digest-bound step; tests use synthetic source only."""
from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
import json

import pytest

from examples.industrial_phm.make_example import make_example
from phm_design.industrial import fit_project
from phm_design.industrial.__main__ import main
from phm_design.industrial.calibration import assess, fit_cutoff, fit_scorer
from phm_design.industrial.events import evaluate_events
from phm_design.industrial_contracts import ContractRejected
from phm_design.industrial_contracts.contracts import _fingerprint
from phm_design.industrial_contracts.json_io import read_json


def project(root, case="pump", baseline=True):
    path = root / case
    make_example(path, case)
    if baseline:
        trial = read_json(path / "trial.json")
        trial["candidate_families"] = ["statistical"]
        (path / "trial.json").write_text(json.dumps(trial), encoding="utf-8")
    return path, fit_project(path), read_json(path / "calibration.json")


def replay(d, fitted):
    return fitted.replay(read_json(d / "run.json"), d / "observations.csv")


def test_rank_minimum_and_ties():
    assert fit_cutoff(list(range(8)))["status"] == "ABSTAIN"
    assert assess(fit_cutoff([]), 5.)["alarm"] is None
    cut = fit_cutoff([1.] * 9)
    assert cut["threshold"] == 1. and cut["rank"] == 9
    assert assess(cut, 1.)["p_value"] == 1.
    assert not assess(cut, 1.)["alarm"]
    assert assess(cut, 1.000001)["alarm"]
    assert assess(cut, 1.000001)["p_value"] == 0.1
    assert fit_cutoff(list(range(99)), .07)["rank"] == 93


def test_watch_and_clear_boundaries_have_hysteresis():
    cut = fit_cutoff(list(range(9)), alpha=0.1)
    assert assess(cut, 8)["watch"] and not assess(cut, 8)["alarm"]
    assert not assess(cut, 7)["watch"] and not assess(cut, 7)["clear"]
    assert assess(cut, 6)["clear"]


@pytest.mark.parametrize("alpha", [0, -.01, .3, float("inf"), float("nan"), True, "0.1"])
def test_alpha_must_be_prior_finite_fraction(alpha):
    with pytest.raises(ContractRejected, match="ALPHA"):
        fit_cutoff([1], alpha)


@pytest.mark.parametrize("score", [None, float("nan"), -1., True, float("inf")])
def test_scores_are_checked_before_rank_reduction(score):
    with pytest.raises(ContractRejected, match="SCORE"):
        fit_cutoff([0., score, 2.])


def test_third_neighbour_uses_fixed_train_geometry():
    training = [{"x": x, "y": 0} for x in (-1, 0, 1)]
    knn = fit_scorer(training, {"x": 2., "y": 1.}, "knn")
    assert knn([{"y": 2, "x": 0}]) == pytest.approx([(4 + .25) ** .5])
    assert knn([{"x": 1, "y": 0}] * 3) == [1.] * 3
    with pytest.raises(ContractRejected, match="FEATURE_ROW"):
        knn([{"x": 1, "y": 0, "label": 0}])


@pytest.mark.parametrize("case", ["pump", "compressor"])
@pytest.mark.parametrize("method", ["knn", "peak_z"])
def test_grouped_calibration_round_trip_without_calibration_files(tmp_path, case, method):
    d, base, cal = project(tmp_path, case, baseline=False)
    uncalibrated = replay(d, base)
    monitor = base.calibrate(cal, d / "calibration", method=method)
    profile = monitor.calibration_profile
    assert profile["unit"] == ("physical_id" if case == "pump" else "session_id")
    assert len(profile["groups"]) == (1 if case == "pump" else 2)
    assert all(g["n"] == 20 and g["rank"] == 19 for g in profile["groups"])
    assert profile["design_sha256"] == base.receipt["design_sha256"]
    assert monitor.receipt["total_estimator_fit_calls"] == base.receipt["total_estimator_fit_calls"]
    assert "calibration" not in base.receipt
    assert replay(d, base) == uncalibrated
    (d / "calibration").rename(d / "archived")
    restored = base.with_calibration(json.loads(json.dumps(profile)),
                                     expected_sha256=profile["calibration_sha256"])
    profile["scores"].clear()
    cal["records"].clear()
    result = replay(d, restored)
    assert result == replay(d, monitor)
    assert result["windows"][0]["calibrated"]["status"] == "READY"
    assert restored.calibration_profile["scores"]
    assert "scores" not in result["fit"]["calibration"]
    validation = restored.validate(read_json(d / "audit.json"), d / "validation")
    assert validation["aggregate"]["fixed_threshold_comparison"]["tp"] == 6
    assert validation["aggregate"]["single_window_health"]["coverage"] == 1.
    events = evaluate_events(result, read_json(d / "event-truth.json"))
    assert events["calibration_sha256"] == profile["calibration_sha256"]
    if case == "compressor" and method == "knn":
        assert events["detected_events"] == 1 and events["mean_delay_seconds"] == 7
    else:
        assert events["false_alarm_windows"] == [5] and events["missed_events"] == 1


def test_many_correlated_windows_do_not_manufacture_calibration_units(tmp_path):
    d, base, cal = project(tmp_path, "compressor")
    for row in cal["records"]:
        if row["role"] == "CALIBRATION" and row["environment_id"] == "rated":
            row["session_id"] = "one_session"
    calibrated = base.calibrate(cal, d / "calibration")
    groups = calibrated.calibration_profile["groups"]
    assert [g["n"] for g in groups] == [20, 1]
    result = replay(d, calibrated)
    assert not result["events"]
    assert all(r["state"] == "UNKNOWN" and r["calibrated"]["alarm"] is None
               and r["evidence_agreement"] == "INSUFFICIENT" for r in result["windows"])
    summary = calibrated.validate(read_json(d / "audit.json"), d / "validation")
    metric = summary["aggregate"]["single_window_health"]
    assert metric["coverage"] == 0.5
    assert metric["unknown_healthy"] == metric["unknown_fault"] == 3


def test_missing_calibration_context_cannot_borrow_threshold(tmp_path):
    d, base, cal = project(tmp_path, "compressor")
    cal["records"] = [r for r in cal["records"] if r["role"] == "TRAIN"
                      or r["environment_id"] != "rated"]
    calibrated = base.calibrate(cal, d / "calibration")
    assert replay(d, calibrated)["windows"][0]["calibrated"]["n"] == 0
    with pytest.raises(ContractRejected, match="ALREADY_BOUND"):
        calibrated.calibrate(cal, d / "calibration")


@pytest.mark.parametrize(("change", "code"), [
    ("valid", "EVALUATION_ROLE"), ("final", "EVALUATION_ROLE"), ("fault", "HEALTHY"),
    ("unlabelled", "HEALTHY"), ("missing", "MISSING_CALIBRATION"),
    ("metadata", "TRAIN_MISMATCH"), ("identity", "DEVICE_CROSSES"),
    ("context", "NO_TRAIN_REFERENCE"), ("digest", "CSV_SHA256"),
])
def test_external_role_and_integrity_failures(tmp_path, change, code):
    d, base, cal = project(tmp_path)
    last = cal["records"][-1]
    if change == "missing":
        cal = read_json(d / "train.json")
    elif change == "metadata":
        cal["dataset_id"] = "other"
    else:
        patches = {"valid": {"role": "VALIDATION"}, "final": {"role": "FINAL"},
                   "fault": {"label": "PUMP_LOAD"}, "unlabelled": {"label": None},
                   "identity": {"physical_id": "pump_1"}, "context": {"environment_id": "cold"},
                   "digest": {"source_sha256": "0" * 64}}
        last.update(patches[change])
    with pytest.raises(ContractRejected, match=code):
        base.calibrate(cal, d / "calibration")


def test_profile_replay_governance(tmp_path):
    d, base, cal = project(tmp_path)
    p = base.calibrate(cal, d / "calibration").calibration_profile
    digest = p["calibration_sha256"]
    for key in ("alpha", "method", "design_sha256", "signal_sha256", "scores", "records"):
        altered = deepcopy(p)
        altered[key] = None
        with pytest.raises(ContractRejected, match="DIGEST_MISMATCH"):
            base.with_calibration(altered, expected_sha256=digest)
    modified = deepcopy(p)
    modified["groups"][0]["threshold"] = 0
    modified["calibration_sha256"] = _fingerprint(
        {k: v for k, v in modified.items() if k != "calibration_sha256"})
    with pytest.raises(ContractRejected, match="INCONSISTENT"):
        base.with_calibration(modified, expected_sha256=modified["calibration_sha256"])
    card = read_json(d / "monitor.json")
    card["alarm_z"] = 6
    (d / "monitor.json").write_text(json.dumps(card), encoding="utf-8")
    with pytest.raises(ContractRejected, match="DESIGN_MISMATCH"):
        fit_project(d).with_calibration(p, expected_sha256=digest)


@pytest.mark.parametrize("case", ["pump", "compressor"])
def test_calibration_records_are_forbidden_in_replay_and_validation(tmp_path, case):
    d, base, cal = project(tmp_path, case)
    m = base.calibrate(cal, d / "calibration")
    run = read_json(d / "run.json")
    audit = read_json(d / "audit.json")
    field = "physical_id" if case == "pump" else "session_id"
    audit["records"][-1][field] = run[field] = cal["records"][-1][field]
    with pytest.raises(ContractRejected, match="REUSED"):
        m.replay(run, d / "observations.csv")
    with pytest.raises(ContractRejected, match="CROSSES"):
        m.validate(audit, d / "validation")


def test_temporal_embargo_must_also_cover_calibration(tmp_path):
    d, base, cal = project(tmp_path, "compressor")
    m = base.calibrate(cal, d / "calibration")
    audit = read_json(d / "audit.json")
    audit["records"][-12].update(start_utc="2026-01-01T12:20:00Z",
                                 end_utc="2026-01-01T12:20:08Z")
    with pytest.raises(ContractRejected, match="EMBARGO"):
        m.validate(audit, d / "validation")
    path = d / "observations.csv"
    raw = path.read_bytes().replace(b"2026-01-03T00:", b"2026-01-01T12:")
    path.write_bytes(raw)
    run = read_json(d / "run.json")
    run["source_sha256"] = sha256(raw).hexdigest()
    with pytest.raises(ContractRejected, match="EMBARGO"):
        m.replay(run, path)


def test_normalized_signal_reuse_even_if_bytes_differ(tmp_path):
    d, base, cal = project(tmp_path)
    m = base.calibrate(cal, d / "calibration")
    entry = cal["records"][-1]
    source = (d / "calibration" / (entry["record_id"] + ".csv")).read_bytes()
    raw = source.replace(b"\n", b"\r\n")
    path = d / "observations.csv"
    path.write_bytes(raw)
    run = read_json(d / "run.json")
    run["source_sha256"] = sha256(raw).hexdigest()
    with pytest.raises(ContractRejected, match="PROTECTED_SIGNAL"):
        m.replay(run, path)
    audit = read_json(d / "audit.json")
    row = audit["records"][-1]
    row.update(source_sha256=run["source_sha256"], start_utc=entry["start_utc"],
               end_utc=entry["end_utc"])
    (d / "validation" / (row["record_id"] + ".csv")).write_bytes(raw)
    with pytest.raises(ContractRejected, match="PROTECTED_SIGNAL"):
        m.validate(audit, d / "validation")


def test_cli_does_not_need_truth_or_validation_during_calibration(tmp_path, capsys):
    d, base, _ = project(tmp_path, "compressor")
    profile = d / "profile.json"
    args = ["--project", str(d)]
    (d / "event-truth.json").rename(d / "sealed.json")
    (d / "audit.json").rename(d / "closed.json")
    assert main(["calibrate", *args, "--manifest", str(d / "calibration.json"),
                 "--calibration-dir", str(d / "calibration"), "--method", "knn",
                 "--output", str(profile)]) == 0
    digest = read_json(profile)["calibration_sha256"]
    report = d / "new.json"
    replay_args = ["replay", *args, "--run", str(d / "run.json"),
                   "--observations", str(d / "observations.csv"),
                   "--profile", str(profile), "--output", str(report)]
    with pytest.raises(SystemExit):
        main(replay_args)
    assert "ARCHIVED_DIGEST" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main([*replay_args, "--expected-calibration-sha256", "0" * 64])
    assert not report.exists()
    assert main([*replay_args, "--expected-calibration-sha256", digest]) == 0
    output = d / "events.json"
    assert main(["events", "--report", str(report), "--truth", str(d / "sealed.json"),
                 "--output", str(output)]) == 0
    assert read_json(output)["mean_delay_seconds"] == 7
    assert main(["validate", *args, "--audit", str(d / "closed.json"),
                 "--validation-dir", str(d / "validation"), "--profile", str(profile),
                 "--expected-calibration-sha256", digest, "--output", str(d / "scores.json")]) == 0
