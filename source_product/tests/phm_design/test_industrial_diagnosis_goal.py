"""Opt-in grouped recall/specificity ranking on exactly the existing TRAIN folds."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import pytest

from phm_design.industrial import selection
from phm_design.industrial_contracts import ContractRejected
from phm_design.industrial_contracts.pipeline_design import (
    evaluate_pipeline_study, propose_pipeline_study,
)


def cards(case="bearing"):
    base = Path(__file__).resolve().parents[2] / "examples/industrial_contracts"
    return [json.loads((base / f"{case}_{name}.json").read_text(encoding="utf-8"))
            for name in ("equipment", "train_only", "trial", "train_features")]


def imbalanced():
    equipment, train, trial, _ = cards()
    trial["candidate_families"] = ["linear", "tree"]
    trial["budget"]["max_trials"] = 2
    template = train["records"][0]
    train["records"], features = [], []
    for g in range(3):
        for i in range(10):
            rid = f"window_{g}_{i}"
            train["records"].append({
                **template, "record_id": rid, "session_id": f"session_{rid}",
                "physical_id": f"machine_{g}", "label": "HEALTHY" if i < 8 else "FAULT",
                "source_sha256": sha256(rid.encode()).hexdigest(),
                "start_utc": f"2026-01-01T00:{i:02d}:00Z",
                "end_utc": f"2026-01-01T00:{i+1:02d}:00Z",
            })
            features.append({"record_id": rid,
                             "observations": {"vibration": i, "motor_current": 1}})
    return equipment, train, trial, features


def stub_models(monkeypatch, positive):
    """Reuse the real R94 fit/predict adapter, controlling only estimator outputs."""
    calls = []

    def create(self, algorithm, **options):
        class Fixed:
            def fit(self, x, y):
                calls.append((algorithm, len(x)))

            def predict(self, x):
                return ["FAULT" if row[0] in positive[algorithm] else "HEALTHY" for row in x]
        return Fixed()

    monkeypatch.setattr(selection._SklearnProvider, "create_estimator", create)
    return calls


def test_balanced_goal_changes_winner_without_retraining_for_extra_metrics(monkeypatch):
    args = imbalanced()
    original = deepcopy(args)
    calls = stub_models(monkeypatch, {"LogisticRegression": set(),
                                      "DecisionTreeClassifier": {5, 6, 7, 8, 9}})
    _, default = selection.fit_diagnosis(*args)
    assert default["selected_pipeline"]["algorithm_family"] == "linear"
    assert "selection_objective" not in default
    assert "selection_objective" not in default["source_oof"]
    assert all("source_min_endpoint" not in c for c in default["source_oof"]["candidates"])
    calls.clear()
    model, updated = selection.fit_diagnosis(*args, fault_sensitive=True)
    assert args == original and updated["study_sha256"] == default["study_sha256"]
    assert updated["selected_pipeline"]["algorithm_family"] == "tree"
    assert updated["source_oof"]["shortlist"] == ["pipeline_02", "pipeline_01"]
    assert len(calls) == updated["actual_fit_calls"] == default["actual_fit_calls"] == 7
    assert calls[-1] == ("DecisionTreeClassifier", 30)
    assert all(count == 20 for _, count in calls[:-1])
    assert model.predict([args[-1][-1]["observations"]])[0]["predicted_label"] == "FAULT"
    oof = updated["source_oof"]
    assert oof["selection_objective"] == updated["selection_objective"] == "MAXIMIN_RECALL_SPECIFICITY"
    assert oof["selection_objective_sha256"] == updated["selection_objective_sha256"]
    assert len(oof["selection_objective_sha256"]) == 64
    majority, balanced = oof["candidates"]
    assert majority["source_min_endpoint"] == 0 and majority["source_worst_group_accuracy"] == .8
    assert balanced["source_worst_group_accuracy"] == .7
    assert balanced["source_worst_group_recall"] == balanced["source_group_macro_recall"] == 1
    assert balanced["source_worst_group_specificity"] == balanced["source_group_macro_specificity"] == .625
    assert balanced["source_min_endpoint"] == .625
    assert balanced["source_macro_balanced_accuracy"] == .8125
    assert all(g["tp"] == 2 and g["tn"] == 5 and g["fn"] == 0 and g["fp"] == 3
               for g in balanced["endpoint_groups"])
    json.dumps(updated, allow_nan=False)


@pytest.mark.parametrize(("linear", "tree", "winner"), [
    # At equal worst endpoint, better balanced mean wins.
    ({1, 2, 3, 4, 8}, {1, 2, 3, 4, 8, 9}, "pipeline_02"),
    # At equal worst endpoint and balanced mean, fewer false alarms win.
    ({1, 2, 3, 4, 8, 9}, {8}, "pipeline_02"),
    ({8}, {8}, "pipeline_01"),
])
def test_ranking_tie_breakers(monkeypatch, linear, tree, winner):
    stub_models(monkeypatch, {"LogisticRegression": linear, "DecisionTreeClassifier": tree})
    _, report = selection.fit_diagnosis(*imbalanced(), fault_sensitive=True)
    assert report["selected_pipeline"]["pipeline_id"] == winner


def test_single_class_devices_only_excluded_from_undefined_endpoint():
    _, result = selection.fit_diagnosis(*cards(), fault_sensitive=True)
    for candidate in result["source_oof"]["candidates"]:
        assert candidate["recall_groups"] == candidate["specificity_groups"] == 2
        details = candidate["endpoint_groups"]
        assert len(details) == 4
        assert {g["group_sha256"] for g in details} == {
            v["heldout_group_sha256"] for v in candidate["preprocessor_fit_audit"]}
        assert all((g["recall"] is None) != (g["specificity"] is None) for g in details)
        for metric in ("recall", "specificity"):
            scores = [g[metric] for g in details if g[metric] is not None]
            assert candidate["source_group_macro_" + metric] == sum(scores) / 2
            assert candidate["source_worst_group_" + metric] == min(scores)


def test_group_macro_gives_small_machines_equal_weight(monkeypatch):
    eq, train, trial, features = imbalanced()
    # Device 0 retains only one healthy observation and one missed fault.
    indices = [0, 9, *range(10, 30)]
    train["records"] = [train["records"][i] for i in indices]
    features = [features[i] for i in indices]
    stub_models(monkeypatch, {"LogisticRegression": {0, 8}, "DecisionTreeClassifier": {8}})
    _, report = selection.fit_diagnosis(eq, train, trial, features, fault_sensitive=True)
    candidate = report["source_oof"]["candidates"][0]
    assert candidate["source_group_macro_recall"] == pytest.approx((0 + .5 + .5) / 3)
    assert candidate["source_group_macro_specificity"] == pytest.approx((0 + .875 + .875) / 3)
    assert candidate["source_healthy_false_alarm_fraction"] == pytest.approx(3/17)


def test_healthy_only_preset_and_refusals_do_not_rank():
    _, normal = selection.fit_diagnosis(*cards("compressor"), fault_sensitive=True)
    assert normal["selection_method"] == "PRESET_NORMAL_ONLY_NO_RANKING"
    assert normal["source_oof"] is None and "selection_objective" not in normal
    eq, train, trial, features = cards()
    train["records"].pop()
    features.pop()
    study = propose_pipeline_study(eq, train, trial)
    result = evaluate_pipeline_study(study, eq, train, trial, features, fault_sensitive=True)
    assert result["selection_objective"] == "MAXIMIN_RECALL_SPECIFICITY"
    assert result["actual_fit_calls"] == 0 and not result["shortlist"]


def test_objective_does_not_relax_train_boundary():
    eq, train, trial, features = cards()
    study = propose_pipeline_study(eq, train, trial)
    train["records"][0]["role"] = "VALIDATION"
    with pytest.raises(ContractRejected, match="PROTECTED_ROLE"):
        evaluate_pipeline_study(study, eq, train, trial, features, fault_sensitive=True)
    with pytest.raises(ContractRejected, match="PROTECTED_ROLE"):
        selection.fit_diagnosis(eq, train, trial, features, fault_sensitive=True)


@pytest.mark.parametrize("invalid", [1, None, "false"])
def test_objective_only_accepts_explicit_boolean(invalid):
    eq, train, trial, features = cards()
    study = propose_pipeline_study(eq, train, trial)
    with pytest.raises(ContractRejected, match="BOOLEAN"):
        evaluate_pipeline_study(study, eq, train, trial, features, fault_sensitive=invalid)
    with pytest.raises(ContractRejected, match="BOOLEAN"):
        selection.fit_diagnosis(eq, train, trial, features, fault_sensitive=invalid)
