"""A validation decision must distinguish bad evidence from a weak candidate."""
from copy import deepcopy
import json

import pytest

from examples.industrial_phm.make_example import make_example
from phm_design.industrial import fit_project
from phm_design.industrial.evaluation import _metrics
from phm_design.industrial.gates import evaluate_gate, validate_policy
from phm_design.industrial_contracts import ContractRejected
from phm_design.industrial_contracts.json_io import read_json

POLICY = dict(min_devices=2, min_recall=.8, max_false_alarm=.2, max_regression=.1)
ENDPOINTS = ("model", "single_window_health")


def _outcomes(tp=10, fn=0, fp=0, tn=10, unknown_fault=0, unknown_healthy=0):
    return ([(True, True)] * tp + [(True, False)] * fn
            + [(False, True)] * fp + [(False, False)] * tn
            + [(True, None)] * unknown_fault + [(False, None)] * unknown_healthy)


def _group(asset, environment="rated", *, model=None, single_window_health=None):
    return dict(physical_id=asset, environment_id=environment,
                model=_outcomes() if model is None else model,
                single_window_health=_outcomes() if single_window_health is None else single_window_health)


def _report(*groups):
    total = {name: _metrics([item for g in groups for item in g[name]]) for name in ENDPOINTS}
    return dict(
        schema="phm.autogen.industrial-validation.v1", scope="HELD_OUT_RECORDS_ONLY",
        target="unseen_physical_device", verified_validation_csv_count=total["model"]["records"],
        groups=[dict(g, **{name: _metrics(g[name]) for name in ENDPOINTS}) for g in groups],
        aggregate=total,
    )


@pytest.mark.parametrize("key, value", [
    ("min_devices", True), ("min_devices", 0), ("min_devices", 2.0), ("min_devices", -1),
    ("min_recall", float("nan")), ("min_recall", 1.1), ("max_false_alarm", None),
    ("max_false_alarm", False), ("max_false_alarm", -0.1),
    ("max_regression", float("inf")), ("max_regression", "1"),
    ("allow_missing", True),
])
def test_policy_constraints(key, value):
    with pytest.raises(ContractRejected, match="GATE"):
        validate_policy({**POLICY, key: value})


@pytest.mark.parametrize("bad", [None, [], {}, {"min_devices": 1}])
def test_no_implicit_policy(bad):
    with pytest.raises(ContractRejected, match="GATE_POLICY_FIELDS"):
        validate_policy(bad)


def test_accepts_boundaries_isolated_from_policy_mutations():
    policy = dict(min_devices=1, min_recall=0, max_false_alarm=1, max_regression=0.)
    valid = validate_policy(policy)
    assert valid == policy and valid is not policy


def test_real_validation_report_and_calibration_comparison(tmp_path):
    project = tmp_path / "pump"
    make_example(project)
    base = fit_project(project)
    model = base.calibrate(read_json(project / "calibration.json"), project / "calibration")
    audit = read_json(project / "audit.json")
    old, new = (m.validate(audit, project / "validation") for m in (base, model))
    assert "fixed_threshold_comparison" in new["aggregate"]
    result = evaluate_gate(old, new, POLICY)
    assert result["passed"] and not result["reasons"]
    assert not result["production_approved"]
    assert result["aggregate"]["model"]["delta"]["records"] == 12
    assert result["aggregate"]["single_window_health"]["delta"]["recall"] == 0
    json.dumps(result, allow_nan=False)


def test_initial_acceptance_counts_distinct_devices_and_stable_order():
    candidate = _report(_group("pump2"), _group("pump1"), _group("pump1", "idle"))
    raw = deepcopy(candidate)
    result = evaluate_gate(None, candidate, POLICY)
    assert result["passed"] and result["devices"] == 2 and not result["reasons"]
    assert result["aggregate"]["model"]["basis"] == "INITIAL"
    assert result["aggregate"]["model"]["delta"] is None
    assert [g["physical_id"] for g in result["groups"]] == ["pump1", "pump1", "pump2"]
    assert candidate == raw
    result["groups"][0]["model"]["candidate"]["tp"] = -1
    assert candidate == raw
    result = evaluate_gate(None, candidate, {**POLICY, "min_devices": 3})
    assert not result["passed"] and result["reasons"] == ["INSUFFICIENT_DEVICES"]


@pytest.mark.parametrize("endpoint", ENDPOINTS)
def test_pooled_improvement_cannot_hide_a_group_regression(endpoint):
    bad = _outcomes(8, 2, 2, 8)
    old = _report(_group("pump1"), _group("pump2", **{endpoint: _outcomes(5, 5, 5, 5)}))
    new = _report(_group("pump2"), _group("pump1", **{endpoint: bad}))
    result = evaluate_gate(old, new, POLICY)
    assert not result["passed"]
    assert result["aggregate"][endpoint]["passed"]
    assert result["aggregate"][endpoint]["delta"]["recall"] == .15
    assert result["reasons"] == [
        f"pump1/rated/{endpoint}/RECALL_REGRESSION",
        f"pump1/rated/{endpoint}/FALSE_ALARM_REGRESSION",
    ]


def test_exact_regression_and_quality_boundaries_are_inclusive():
    before = _report(_group("p1", model=_outcomes(9, 1, 1, 9)), _group("p2"))
    after = _report(_group("p1", model=_outcomes(8, 2, 2, 8)), _group("p2"))
    assert evaluate_gate(before, after, POLICY)["passed"]
    assert not evaluate_gate(before, after, dict(POLICY, max_regression=.09999))["passed"]


@pytest.mark.parametrize("outcomes, expected", [
    (_outcomes(7, 3), "LOW_RECALL"),
    (_outcomes(10, 0, 3, 7), "HIGH_FALSE_ALARM"),
    (_outcomes(9, unknown_fault=1), "INCOMPLETE_COVERAGE"),
    (_outcomes(tn=9, unknown_healthy=1), "INCOMPLETE_COVERAGE"),
    (_outcomes(0, 0, 0, 0, 10, 10), "INCOMPLETE_COVERAGE"),
    (_outcomes(0, 0, 0, 20), "BOTH_LABELS_REQUIRED"),
    (_outcomes(20, 0, 0, 0), "BOTH_LABELS_REQUIRED"),
])
def test_insufficient_evidence_or_absolute_failure_is_a_decision(outcomes, expected):
    bad = _group("pump1", model=outcomes, single_window_health=outcomes)
    result = evaluate_gate(None, _report(bad, _group("pump2")), POLICY)
    assert not result["passed"]
    for name in ENDPOINTS:
        assert f"pump1/rated/{name}/{expected}" in result["reasons"]
    json.dumps(result, allow_nan=False)


def test_expansion_requires_absolute_limits_and_pairs_only_previous_population():
    unknown = _outcomes(0, 0, 0, 0, 10, 10)
    old = _report(_group("p1"), _group("p2", model=unknown, single_window_health=unknown))
    new = _report(_group("p1"), _group("p2", model=_outcomes(8, 2, 2, 8)))
    result = evaluate_gate(old, new, {**POLICY, "max_regression": 0})
    assert result["passed"]
    assert result["groups"][1]["model"]["basis"] == "COVERAGE_EXTENSION"
    assert result["groups"][1]["model"]["delta"] is None
    comparison = result["aggregate"]["model"]
    assert comparison["basis"] == "SHARED_GROUPS_ONLY"
    assert comparison["delta"] == {"records": 20, "recall": 0, "false_alarm": 0}
    assert comparison["candidate"]["records"] == 40
    assert not evaluate_gate(old, new, {**POLICY, "min_recall": .81})["passed"]
    assert not evaluate_gate(old, old, POLICY)["passed"]


def test_unpaired_partial_baseline_cannot_claim_extension():
    old = _report(_group("p1", model=_outcomes(9, unknown_fault=1)), _group("p2"))
    new = _report(_group("p1"), _group("p2"))
    result = evaluate_gate(old, new, POLICY)
    assert not result["passed"]
    assert "p1/rated/model/PARTIAL_INCUMBENT_COVERAGE" in result["reasons"]


def test_different_class_populations_rejected_even_with_equal_record_count():
    old = _report(_group("p1"), _group("p2"))
    changed = _outcomes(9, 0, 0, 11)
    new = _report(_group("p1"), _group("p2", model=changed, single_window_health=changed))
    with pytest.raises(ContractRejected, match="POPULATION_MISMATCH"):
        evaluate_gate(old, new, POLICY)


@pytest.mark.parametrize("change", [
    lambda r: r.update(groups=[]),
    lambda r: r.update(scope="TRAIN"),
    lambda r: r.update(verified_validation_csv_count=True),
    lambda r: r.update(verified_validation_csv_count=1),
    lambda r: r["groups"][0].update(environment_id="changed"),
    lambda r: r["groups"][0].update(physical_id="p2"),
    lambda r: r["groups"][0].update(physical_id=[]),
    lambda r: r["groups"][0].pop("model"),
    lambda r: r["groups"][0]["model"].update(tp=True),
    lambda r: r["groups"][0]["model"].update(coverage=float("nan")),
    lambda r: r["groups"][0]["model"].update(fault_recall_on_scored=False),
    lambda r: r["aggregate"]["model"].update(unknown_fault=-1),
    lambda r: r["aggregate"]["model"].pop("records"),
    lambda r: r["aggregate"].update(model=_metrics(_outcomes(19, 1, 0, 20))),
    lambda r: r["groups"][0].update(single_window_health=_metrics(_outcomes(9, 0, 0, 11))),
    lambda r: r.update(target="future_same_device"),
])
def test_invalid_validation_evidence_is_rejected(change):
    prior = _report(_group("p1"), _group("p2"))
    bad = deepcopy(prior)
    change(bad)
    with pytest.raises(ContractRejected, match="GATE"):
        evaluate_gate(prior, bad, POLICY)
