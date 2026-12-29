"""Grouped selection, refit and abstention on synthetic R93 examples."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

import pytest

from phm_design.industrial.selection import fit_diagnosis
from phm_design.industrial_contracts import ContractRejected
from phm_design.industrial_contracts.pipeline_design import fit_preprocessor
from phm_design.industrial_contracts.torch_like_bridge import (
    ProviderRefused, TorchLikeTabularCandidate,
)

EXAMPLES = Path(__file__).resolve().parents[2] / "examples/industrial_contracts"


def data(device="bearing"):
    return [
        json.loads((EXAMPLES / f"{device}_{kind}.json").read_text(encoding="utf-8"))
        for kind in ("equipment", "train_only", "trial", "train_features", "inference_features")
    ]


@pytest.mark.parametrize("backend", ["sklearn", "torch_like"])
def test_group_selection_then_full_refit_and_inference(backend):
    if backend == "torch_like":
        pytest.importorskip("torch_like")
    equipment, train, trial, features, incoming = data()
    predictor, receipt = fit_diagnosis(equipment, train, trial, features, backend=backend)
    assert receipt["status"] == "FITTED"
    assert receipt["provider"] == receipt["refit"]["provider"] == backend
    assert receipt["source_oof"]["actual_fit_calls"] == 32
    assert receipt["actual_fit_calls"] == 33
    assert receipt["refit"]["preprocessor_fit_count"] == 4
    assert receipt["selected_pipeline"]["pipeline_id"] == receipt["source_oof"]["shortlist"][0]
    assert not receipt["independent_model_validated"] and not receipt["production_qualified"]
    json.dumps(receipt, allow_nan=False)
    expected = predictor.predict(incoming)
    assert [v["predicted_label"] for v in expected] == ["HEALTHY", "FAULT"]
    trial["input_channels"].reverse()
    receipt["selected_pipeline"]["input_channels"].clear()
    assert predictor.predict(incoming) == expected
    for bad in ({"label": "FAULT"}, {"motor_current": True}, {"vibration": float("nan")}):
        with pytest.raises(ContractRejected):
            predictor.predict([{**incoming[0], **bad}])


def test_refit_replays_chosen_transform_and_binds_features_by_record_id():
    equipment, train, trial, features, _ = data()
    trial["candidate_families"] = ["linear"]
    trial["budget"]["max_trials"] = 2
    matrix = [[1, 100], [3, 300], [2, 500], [4, 600]]
    for item, row in zip(features, matrix, strict=True):
        item["observations"] = dict(zip(trial["input_channels"], row, strict=True))
    predictor, receipt = fit_diagnosis(equipment, train, trial, features[::-1])
    assert receipt["selected_pipeline"]["preprocessing"] == "standard_scale"
    expected = fit_preprocessor("standard_scale", trial["input_channels"], matrix)
    assert receipt["refit"]["preprocessor_state_sha256"] == expected["state_sha256"]
    predictions = predictor.predict([f["observations"] for f in features])
    assert [p["predicted_label"] for p in predictions] == [r["label"] for r in train["records"]]
    _, same = fit_diagnosis(equipment, train, trial, features)
    assert receipt["features_sha256"] == same["features_sha256"]
    features[0]["observations"]["vibration"] += 0.1
    _, changed = fit_diagnosis(equipment, train, trial, features)
    assert changed["study_sha256"] == same["study_sha256"]
    assert changed["features_sha256"] != same["features_sha256"]


@pytest.mark.parametrize("backend", ["sklearn", "torch_like"])
def test_isolation_forest_preset_never_ranks_normal_only_data(backend):
    if backend == "torch_like":
        pytest.importorskip("torch_like")
    equipment, train, trial, features, incoming = data("compressor")
    model, receipt = fit_diagnosis(equipment, train, trial, features, backend=backend)
    assert receipt["provider"] == backend and receipt["actual_fit_calls"] == 1
    assert receipt["source_oof"] is None
    assert receipt["selection_method"] == "PRESET_NORMAL_ONLY_NO_RANKING"
    assert receipt["refit"]["native_algorithm"] == "IsolationForest"
    assert len(model.predict(incoming)) == len(incoming)
    train["records"][0]["label"] = "ANOMALY"
    with pytest.raises(ContractRejected, match="NORMAL_ONLY"):
        fit_diagnosis(equipment, train, trial, features, backend=backend)


def test_unsupported_or_insufficient_training_never_fits(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("provider fit should not occur")

    monkeypatch.setattr(TorchLikeTabularCandidate, "fit", forbidden)
    equipment, train, trial, features, _ = data("compressor")
    trial["candidate_families"] = ["statistical"]
    model, result = fit_diagnosis(equipment, train, trial, features)
    assert model is None and result["status"] == "HEALTH_BASELINE_ONLY"
    assert result["provider"] is None and result["actual_fit_calls"] == 0
    trial["candidate_families"].append("isolation_forest")
    _, result = fit_diagnosis(equipment, train, trial, features)
    assert result["status"] == "ABSTAIN" and "PRESET" in result["reason"]
    equipment, train, trial, features, _ = data()
    for families, reason in ((["tcn"], "NO_IMPLEMENTED_PROVIDER"),
                             (["linear"], "INSUFFICIENT_INDEPENDENT_SOURCE_DEVICES")):
        trial["candidate_families"] = families
        model, result = fit_diagnosis(equipment, train, trial, features)
        assert model is None and result["actual_fit_calls"] == 0
        assert result["status"] == "ABSTAIN" and reason in result["reason"]
        train["records"].pop()
        features.pop()


def _extend_devices(train, features, count=2):
    for i in range(count):
        record = deepcopy(train["records"][i])
        feature = deepcopy(features[i])
        rid = f"extra{i}"
        record.update(record_id=rid, physical_id=rid, source_sha256=sha256(rid.encode()).hexdigest())
        feature.update(record_id=rid)
        train["records"].append(record)
        features.append(feature)


def test_cross_environment_reuse_is_blocked_even_for_train_only_records():
    equipment, train, trial, features, _ = data()
    _extend_devices(train, features)
    trial.update(validation_target="unseen_environment", candidate_families=["tree"])
    trial["budget"]["max_trials"] = 1
    for record in train["records"][-2:]:
        record["environment_id"] = "speed_C"
    _, ok = fit_diagnosis(equipment, train, trial, features)
    assert ok["actual_fit_calls"] == 4
    first, last = train["records"][0], train["records"][-1]
    last["physical_id"] = first["physical_id"]
    for key in ("physical_id", "source_sha256"):
        last[key] = first[key]
        model, receipt = fit_diagnosis(equipment, train, trial, features)
        assert model is None and receipt["status"] == "ABSTAIN"
        assert key.upper() in receipt["reason"] and receipt["actual_fit_calls"] == 0


def test_refit_is_counted_against_hard_source_limit():
    equipment, train, trial, features, _ = data()
    _extend_devices(train, features, 4)
    model, receipt = fit_diagnosis(equipment, train, trial, features)
    assert model is None and receipt["actual_fit_calls"] == 0
    assert receipt["reason"] == "INDUSTRIAL_NO_FIT_BUDGET_FOR_REFIT"


def test_contract_rejected_before_fitting_or_skipping_model():
    equipment, train, trial, features, _ = data()
    trial["candidate_families"] = ["statistical"]
    with pytest.raises(ContractRejected, match="UNKNOWN_BACKEND"):
        fit_diagnosis(equipment, train, trial, features, backend="guess")
    features[0]["observations"]["ground_truth"] = 0.0
    with pytest.raises(ContractRejected, match="TARGET_LEAK"):
        fit_diagnosis(equipment, train, trial, features)
    train["records"][0]["role"] = "VALIDATION"
    with pytest.raises(ContractRejected, match="PROTECTED_ROLE"):
        fit_diagnosis(equipment, train, trial, features)


def test_r94_copies_trial_and_rejects_truncated_provider_output(monkeypatch):
    from phm_design.industrial.selection import _SklearnProvider
    equipment, train, trial, features, incoming = data()
    candidate = TorchLikeTabularCandidate("tree", provider=_SklearnProvider())
    candidate.fit(equipment, train, trial, features)
    trial["input_channels"].clear()
    assert len(candidate.predict(incoming)) == 2
    monkeypatch.setattr(candidate._runtime, "predict", lambda x: ["HEALTHY"])
    with pytest.raises(ProviderRefused, match="SHAPE_MISMATCH"):
        candidate.predict(incoming)


def test_late_runtime_import_failure_is_a_provider_refusal():
    class MissingDependency:
        def get_estimator_info(self, name):
            return {"kind": "classification"}

        def create_estimator(self, name, **options):
            return object()

        def as_runtime(self, estimator):
            raise ModuleNotFoundError("No module named torch", name="torch")

    eq, train, trial, features, _ = data()
    model = TorchLikeTabularCandidate("linear", provider=MissingDependency())
    with pytest.raises(ProviderRefused, match="DEPENDENCY_UNAVAILABLE: torch"):
        model.fit(eq, train, trial, features)
