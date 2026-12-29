"""End-to-end acceptance and refusal cases for the offline PHM entry point."""
from __future__ import annotations

from hashlib import sha256
import json

import pytest

from examples.industrial_phm.make_example import make_example
from phm_design.industrial import fit_project
from phm_design.industrial.__main__ import main
from phm_design.industrial.health import Alarm, fit_reference, score_health
from phm_design.industrial_contracts import ContractRejected
from phm_design.industrial_contracts.json_io import read_json


def _card(project, name, **changes):
    path = project / f"{name}.json"
    value = read_json(path)
    if changes:
        value.update(changes)
        path.write_text(json.dumps(value), encoding="utf-8")
    return value


def _demo(root, case="pump", *, baseline=True):
    project = root / case
    make_example(project, case)
    if baseline:
        _card(project, "trial", candidate_families=["statistical"])
    return project


def _replay(model, project):
    return model.replay(_card(project, "run"), project / "observations.csv")


@pytest.mark.parametrize("case", ["pump", "compressor"])
@pytest.mark.parametrize("optional", [False, True])
def test_end_to_end_observations_and_heldout_records(tmp_path, case, optional):
    options = {}
    if optional:
        pytest.importorskip("torch_like.diagnostics")
        pytest.importorskip("dor")
        options.update(backend="torch_like", covariance=True, localization="dor")
    d = _demo(tmp_path, case, baseline=False)
    fitted = fit_project(d, **options)
    result = _replay(fitted, d)
    assert result["window_count"] == 10
    assert result["windows"][1]["state"] == "WATCH"
    assert result["windows"][2]["state"] == "NORMAL"
    assert [(x["window"], x["event"]) for x in result["events"]] == [(7, "OPEN"), (10, "CLOSE")]
    assert result["windows"][8]["state"] == "ALARM"
    assert result["last_state"] == "NORMAL"
    assert result["fit"]["rul"]["status"] == "UNSUPPORTED"
    assert not result["fit"]["control_actions_enabled"]
    assert result["fit"]["total_estimator_fit_calls"] == (25 if case == "pump" else 2)
    assert all(r["reference"]["n"] == 12 for r in result["fit"]["health_references"])
    onset = result["windows"][6]
    assert onset["localization"]["candidates"][0]["component"] == case
    assert onset["evidence_agreement"] == "AGREE"
    assert onset["model_prediction"]["predicted_label"] != "NORMAL"
    if optional:
        assert onset["localization"]["backend"] == "dor"
        assert 0 <= onset["torch_like_health"]["health_index"] <= 1
    else:
        assert onset["torch_like_health"] is None
    if case == "compressor":
        assert 4 in result["disagreement_windows"]
        assert len(result["fit"]["models"]) == 2
        assert {r["context"][1] for r in result["fit"]["models"]} == {"rated", "idle"}
    report = fitted.validate(_card(d, "audit"), d / "validation")
    assert report["fit"] == result["fit"]
    assert report["aggregate"]["model"]["records"] == 12
    assert report["aggregate"]["single_window_health"]["tp"] == 6
    assert report["aggregate"]["single_window_health"]["tn"] == 6
    assert not report["continuous_alarm_evaluated"]
    assert len(report["groups"]) == 2
    assert _replay(fitted, d) == result
    json.dumps(report, allow_nan=False)


def test_debounce_exact_boundaries():
    alarm = Alarm(dict(alarm_z=5, warning_z=3, clear_z=2, raise_windows=2, clear_windows=2))
    assert [alarm.update(x) for x in (5, 3, 5, 5, 2, 3, 2, 2)] == [
        ("WATCH", None), ("WATCH", None), ("WATCH", None), ("ALARM", "OPEN"),
        ("ALARM", None), ("ALARM", None), ("ALARM", None), ("NORMAL", "CLOSE")]


def test_robust_health_scale_floor_and_bounds():
    reference = fit_reference([{"P": x, "T": 0} for x in (2, 3, 4)], {"P": .1, "T": .5})
    assert reference["center"] == {"P": 3, "T": 0}
    assert reference["scale"] == {"P": 1.4826, "T": .5}
    assert score_health(reference, {"P": 3, "T": -1.5})["health_index"] == .5
    assert score_health(reference, reference["center"])["health_index"] == 1.
    with pytest.raises(ContractRejected):
        score_health(reference, {"P": True, "T": 0})


def test_unknown_context_and_missing_reference_never_report_normal(tmp_path):
    d = _demo(tmp_path, "compressor")
    fit = fit_project(d)
    _card(d, "run", environment_id="cold_start")
    result = _replay(fit, d)
    assert not result["events"] and result["last_state"] == "UNKNOWN"
    assert all(w["health"] is w["model_prediction"] is None for w in result["windows"])
    audit = _card(d, "audit")
    for row in audit["records"]:
        if row["role"] == "VALIDATION":
            row["environment_id"] = "cold_start"
    stats = fit.validate(audit, d / "validation")["aggregate"]
    for metric in stats.values():
        assert metric["unknown_fault"] == metric["unknown_healthy"] == 6
        assert metric["fault_recall_on_scored"] is None
        assert metric["faults_detected_over_all_faults"] == 0
        assert metric["coverage"] == 0


def test_healthy_reference_requires_independent_coverage(tmp_path):
    d = _demo(tmp_path)
    records = _card(d, "train")["records"]
    _card(d, "train", records=records[:6])
    assert _replay(fit_project(d), d)["last_state"] == "UNKNOWN"


def test_future_changes_cannot_change_earlier_windows_or_references(tmp_path):
    d = _demo(tmp_path, "compressor", baseline=False)
    monitor = fit_project(d)
    before = _replay(monitor, d)
    before["fit"]["policy"].clear()
    before["fit"]["health_references"].clear()
    path = d / "observations.csv"
    lines = path.read_bytes().splitlines(keepends=True)
    path.write_bytes(b"".join(lines[:1 + 7 * 8]))
    _card(d, "run", source_sha256=sha256(path.read_bytes()).hexdigest())
    after = _replay(monitor, d)
    assert after["windows"] == before["windows"][:7]
    assert after["last_state"] == "ALARM"
    assert after["fit"]["policy"] and after["fit"]["health_references"]


@pytest.mark.parametrize(("change", "reason"), [
    (lambda s: s.replace("pressure,", "pressure,label,"), "HEADER_OR_TARGET"),
    (lambda s: s.replace("pressure,motor_current", "motor_current,pressure"), "HEADER"),
    (lambda s: s.replace("00:00:01Z", "00:00:02Z"), "TIMESTAMP_GAP"),
    (lambda s: s.replace("00:00:01Z", "00:00:00Z"), "TIMESTAMP_GAP"),
    (lambda s: s.replace("00:00:01Z", "00:00:01"), "INVALID_UTC"),
    (lambda s: s.replace("00:00:01Z,", "00:00:01Z,NaN", 1), "SENSOR_NUMBER"),
    (lambda s: s.replace("00:00:01Z,", "00:00:01Z,1e999,", 1), "ROW_WIDTH"),
    (lambda s: s.replace(s.splitlines()[1].split(",")[1], "1e999"), "OUT_OF_RANGE"),
    (lambda s: "\n".join(s.splitlines()[:-1]), "PARTIAL_WINDOW"),
])
def test_refuse_malformed_observations_even_after_rehash(tmp_path, change, reason):
    d = _demo(tmp_path)
    target = d / "observations.csv"
    raw = change(target.read_text(encoding="utf-8")).encode()
    target.write_bytes(raw)
    _card(d, "run", source_sha256=sha256(raw).hexdigest())
    with pytest.raises(ContractRejected, match=reason):
        _replay(fit_project(d), d)


def test_duplicate_reencoded_measurements_crossing_roles(tmp_path):
    d = _demo(tmp_path)
    source = _card(d, "train")["records"][0]
    audit = _card(d, "audit")
    target = audit["records"][-1]
    raw = (d / "train" / (source["record_id"] + ".csv")).read_bytes().replace(b"\n", b"\r\n")
    target.update(start_utc=source["start_utc"], end_utc=source["end_utc"],
                  source_sha256=sha256(raw).hexdigest())
    (d / "validation" / (target["record_id"] + ".csv")).write_bytes(raw)
    fit = fit_project(d)
    with pytest.raises(ContractRejected, match="VALIDATION_REUSES_TRAIN_SIGNAL"):
        fit.validate(audit, d / "validation")
    (d / "observations.csv").write_bytes(raw)
    _card(d, "run", source_sha256=target["source_sha256"])
    with pytest.raises(ContractRejected, match="REPLAY_REUSES_TRAIN_SIGNAL"):
        _replay(fit, d)


def test_time_and_asset_separation(tmp_path):
    d = _demo(tmp_path)
    _card(d, "run", physical_id="pump_1")
    with pytest.raises(ContractRejected, match="DEVICE_REUSED"):
        _replay(fit_project(d), d)
    records = _card(d, "train")["records"]
    records[0]["end_utc"] = records[1]["end_utc"]
    _card(d, "train", records=records)
    with pytest.raises(ContractRejected, match="OVERLAPPING"):
        fit_project(d)
    c = _demo(tmp_path, "compressor")
    _card(c, "train", split_protocol=dict(mode="temporal_forward", embargo_seconds=200000))
    with pytest.raises(ContractRejected, match="EMBARGO"):
        _replay(fit_project(c), c)
    _card(c, "run", physical_id="other")
    with pytest.raises(ContractRejected, match="UNSEEN_TEMPORAL"):
        _replay(fit_project(c), c)


@pytest.mark.parametrize(("what", "reason"), [
    ("train_digest", "CSV_SHA256"), ("run_digest", "CSV_SHA256"),
    ("time", "RECORD_TIME"), ("unit", "UNIT_MISMATCH"), ("target", "INVALID_RUN_CARD"),
    ("sampling", "SAMPLING_HZ"), ("trial", "UNAVAILABLE_TRIAL_INPUT"),
    ("role", "PROTECTED_ROLE"), ("no_label", "CONFIRMED_HEALTHY"),
    ("threshold", "THRESHOLD_ORDER"), ("persistence", "PERSISTENCE"),
    ("floor", "SCALE_FLOOR"), ("metadata", "AUDIT_TRAIN_MISMATCH"),
    ("validation_digest", "CSV_SHA256"), ("truth", "VALIDATION_TRUTH"),
    ("final", "NO_CALIBRATION_OR_FINAL"),
])
def test_guardrails(tmp_path, what, reason):
    d = _demo(tmp_path, "compressor" if what == "no_label" else "pump")
    rows = _card(d, "train")["records"]
    sensors = _card(d, "equipment")["channels"]
    audit = _card(d, "audit")
    if what == "train_digest":
        (d / "train/r000.csv").write_bytes(b"changed")
    if what == "run_digest":
        _card(d, "run", source_sha256="0"*64)
    if what == "time":
        rows[0]["end_utc"] = "2026-01-01T00:00:07Z"
    if what == "unit":
        _card(d, "run", units={"pressure": "Pa", "motor_current": "A"})
    if what == "target":
        _card(d, "run", label="NORMAL")
    if what == "sampling":
        sensors[1]["sampling_hz"] = 50
    if what == "trial":
        sensors[1]["available_at_decision"] = False
    if what == "role":
        rows[-1]["role"] = "FINAL"
    if what == "no_label":
        rows[0]["label"] = None
    if what == "threshold":
        _card(d, "monitor", warning_z=5.)
    if what == "persistence":
        _card(d, "monitor", raise_windows=True)
    if what == "floor":
        _card(d, "monitor", scale_floor={"pressure": 0., "motor_current": .1})
    if what == "metadata":
        audit["records"][0]["label"] = "PUMP_LOAD"
    if what == "validation_digest":
        audit["records"][-1]["source_sha256"] = "0" * 64
    if what == "truth":
        audit["records"][-1]["label"] = None
    if what == "final":
        audit["records"][-1].update(role="FINAL", physical_id="unused")
    _card(d, "train", records=rows)
    _card(d, "equipment", channels=sensors)
    with pytest.raises(ContractRejected, match=reason):
        m = fit_project(d)
        _replay(m, d)
        m.validate(audit, d / "validation")


def test_cli_roles_no_overwrite_and_design_lock(tmp_path, capsys):
    d = _demo(tmp_path)
    out = tmp_path / "fit.json"
    args = ["--project", str(d), "--output", str(out)]
    original = (d / "audit.json").read_bytes()
    (d / "audit.json").write_bytes(b"not accessible to design")
    assert main(["fit", *args]) == 0
    digest = read_json(out)["design_sha256"]
    assert digest == fit_project(d).receipt["design_sha256"]
    with pytest.raises(SystemExit):
        main(["fit", *args])
    assert read_json(out)["design_sha256"] == digest
    args[-1] = str(tmp_path / "validation.json")
    validate = ["validate", *args, "--audit", str(d/"audit.json"),
                "--validation-dir", str(d/"validation"), "--expected-design-sha256"]
    with pytest.raises(SystemExit):
        main([*validate, "0"*64])
    assert "DESIGN_CHANGED_AFTER_FIT" in capsys.readouterr().err
    (d / "audit.json").write_bytes(original)
    assert main([*validate, digest]) == 0
    assert read_json(args[-1])["aggregate"]["single_window_health"]["coverage"] == 1
    args[-1] = str(tmp_path / "session.json")
    assert main(["replay", *args, "--run", str(d/"run.json"),
                 "--observations", str(d/"observations.csv"),
                 "--expected-design-sha256", digest]) == 0
    assert read_json(args[-1])["events"][0]["event"] == "OPEN"


@pytest.mark.parametrize("bad", ['{"a":1,"a":2}', '{"x":1e999}', '{"x":NaN}'])
def test_strict_json(tmp_path, bad):
    p = tmp_path / "bad.json"
    p.write_text(bad, encoding="utf-8")
    with pytest.raises(ContractRejected):
        read_json(p)


def test_supervised_unseen_condition_has_no_healthy_extrapolation(tmp_path):
    d = _demo(tmp_path, baseline=False)
    _card(d, "trial", validation_target="unseen_environment")
    records = _card(d, "train")["records"]
    for r in records:
        r["environment_id"] = "condition_" + r["physical_id"]
    _card(d, "train", records=records)
    fit = fit_project(d)
    result = _replay(fit, d)
    assert result["last_state"] == "UNKNOWN"
    assert result["windows"][0]["model_prediction"] is not None
    assert result["windows"][0]["health"] is None
    _card(d, "run", environment_id=records[0]["environment_id"])
    with pytest.raises(ContractRejected, match="ENVIRONMENT_REUSED"):
        _replay(fit, d)
    _card(d, "trial", candidate_families=["statistical"])
    with pytest.raises(ContractRejected, match="NEEDS_SUPERVISED"):
        fit_project(d)


def test_source_roles_do_not_trigger_unrelated_file_reads(tmp_path):
    d = _demo(tmp_path)
    _card(d, "train", records=_card(d, "audit")["records"])
    (d / "train/r000.csv").unlink()
    with pytest.raises(ContractRejected, match="PROTECTED_ROLE"):
        fit_project(d)


def test_duplicate_windows_within_training_cannot_pad_reference(tmp_path):
    d = _demo(tmp_path)
    records = _card(d, "train")["records"]
    source, target = records[0], records[6]
    csv = (d / "train" / (source["record_id"] + ".csv")).read_bytes()
    encoded = csv.replace(b"\n", b"\r\n")
    (d / "train" / (target["record_id"] + ".csv")).write_bytes(encoded)
    target.update(source_sha256=sha256(encoded).hexdigest(),
                  start_utc=source["start_utc"], end_utc=source["end_utc"])
    _card(d, "train", records=records)
    with pytest.raises(ContractRejected, match="DUPLICATE_NORMALIZED"):
        fit_project(d)


def test_locked_design_changes_when_policy_changes(tmp_path):
    d = _demo(tmp_path)
    before = fit_project(d).receipt
    _card(d, "monitor", alarm_z=7.5)
    after = fit_project(d).receipt
    assert before["design_sha256"] != after["design_sha256"]
    assert before["train_sha256"] == after["train_sha256"]
