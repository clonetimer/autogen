"""Fit an in-memory diagnostic predictor from TRAIN window features only.

R96 performs grouped model selection for binary fault labels. Healthy-only
anomaly detection uses a single prescribed estimator without ranking it.
"""

from __future__ import annotations

from copy import deepcopy

from ..industrial_contracts import ContractRejected, compile_source_plan
from ..industrial_contracts.contracts import FORBIDDEN_INPUT
from ..industrial_contracts.design_engine import _sha, _source_table
from ..industrial_contracts.pipeline_design import (
    _selection_objective, apply_preprocessor, evaluate_pipeline_study,
    fit_preprocessor, propose_pipeline_study,
)
from ..industrial_contracts.torch_like_bridge import (
    ProviderRefused, TorchLikeTabularCandidate, _torch_like_provider, _vector_rows,
)


class _SklearnRuntime:
    """Minimal R94 runtime interface, with no persistence or dynamic imports."""

    def __init__(self, estimator):
        self.fit = estimator.fit
        self.predict = estimator.predict

    def supports(self, operation):
        return operation in ("fit", "predict")


class _SklearnProvider:
    provider_name = "sklearn"
    as_runtime = _SklearnRuntime

    def __init__(self):
        try:
            from sklearn import __version__
            from sklearn.ensemble import IsolationForest, RandomForestClassifier
            from sklearn.linear_model import LogisticRegression
            from sklearn.tree import DecisionTreeClassifier
        except ImportError as exc:
            raise ProviderRefused("INDUSTRIAL_SKLEARN_UNAVAILABLE") from exc

        self.__version__ = __version__
        self.estimators = {
            "LogisticRegression": (LogisticRegression, "classification"),
            "DecisionTreeClassifier": (DecisionTreeClassifier, "classification"),
            "RandomForestClassifier": (RandomForestClassifier, "classification"),
            "IsolationForest": (IsolationForest, "anomaly_detection"),
        }

    def get_estimator_info(self, name):
        return {"kind": self.estimators[name][1]}

    def create_estimator(self, name, **kwargs):
        return self.estimators[name][0](**kwargs)


class _Predictor:
    def __init__(self, input_channels, state, model):
        self._channels = tuple(input_channels)
        self._state = state
        self._model = model

    def predict(self, observations):
        """Accept exactly the trial channels, even if selection dropped some."""
        rows = _vector_rows(observations, self._channels)
        sensors = self._state["input_channels"]
        indices = [self._channels.index(name) for name in sensors]
        matrix = [[row[i] for i in indices] for row in rows]
        values = apply_preprocessor(self._state, matrix)
        return self._model.predict([dict(zip(sensors, row, strict=True)) for row in values])


def _refit(equipment, train, trial, table, pipeline, provider):
    sensors = pipeline["input_channels"]
    ids = [record["record_id"] for record in train["records"]]
    matrix = [[table[rid][c] for c in sensors] for rid in ids]
    state = fit_preprocessor(pipeline["preprocessing"], sensors, matrix)
    rows = apply_preprocessor(state, matrix)
    observations = [
        {"record_id": rid, "observations": dict(zip(sensors, row, strict=True))}
        for rid, row in zip(ids, rows, strict=True)
    ]
    family = pipeline["algorithm_family"]
    task = {**trial, "input_channels": sensors, "candidate_families": [family]}
    model = TorchLikeTabularCandidate(
        family, provider=provider, design_options=pipeline["hyperparameters"]
    ).fit(equipment, train, task, observations)
    refit = {
        **model.resource_receipt(),
        "preprocessor_state_sha256": state["state_sha256"],
        "preprocessor_fit_count": len(ids),
    }
    return _Predictor(trial["input_channels"], state, model), refit


def _screen(study, train, trial):
    if len(trial["labels"]) != 2:
        return "INDUSTRIAL_BINARY_CLASSIFICATION_REQUIRED"
    if study["screening_refusal"]:
        return study["screening_refusal"]
    # Reserve the full-TRAIN refit before starting any cross-validation.
    if study["planned_source_fit_calls"] + 1 > study["hard_fit_limit"]:
        return "INDUSTRIAL_NO_FIT_BUDGET_FOR_REFIT"
    if trial["validation_target"] == "unseen_environment":
        # A machine or recording repeated under different conditions would be
        # seen by both sides of at least one R95 leave-environment-out fold.
        for field in ("source_sha256", "physical_id"):
            owners = {}
            for row in train["records"]:
                env = row["environment_id"]
                if owners.setdefault(row[field], env) != env:
                    return f"INDUSTRIAL_{field.upper()}_CROSSES_ENVIRONMENTS"
    return None


def fit_diagnosis(equipment, train, trial, features, *, backend="sklearn",
                  fault_sensitive=False):
    """Return (predictor or None, JSON receipt) for one feature row per TRAIN record.

    Invalid inputs and provider failures raise. A valid but unsupported study
    returns ABSTAIN without fitting. The statistical-only case delegates to the
    caller's independent health baseline. No production approval is inferred.
    Fault-sensitive ranking reuses the same grouped binary OOF predictions.
    """
    plan = compile_source_plan(equipment, train, trial)
    if type(fault_sensitive) is not bool:
        raise ContractRejected("INDUSTRIAL_FAULT_SENSITIVE_MUST_BE_BOOLEAN")
    if backend not in ("sklearn", "torch_like"):
        raise ContractRejected("INDUSTRIAL_UNKNOWN_BACKEND")
    channels = trial["input_channels"]
    if any(name.lower() in FORBIDDEN_INPUT for name in channels):
        raise ContractRejected("INDUSTRIAL_PROTECTED_CHANNEL")
    table = _source_table(train, features, channels)
    receipt = {
        "schema": "phm.autogen.industrial-selection.v1",
        "status": "ABSTAIN",
        "reason": None,
        "requested_backend": backend,
        "provider": None,
        "equipment_sha256": plan["equipment_sha256"],
        "trial_sha256": plan["trial_sha256"],
        "source_train_sha256": plan["dataset_train_sha256"],
        "features_sha256": _sha(table),
        "actual_fit_calls": 0,
        "selected_pipeline": None,
        "source_oof": None,
        "refit": None,
        "independent_model_validated": False,
        "production_qualified": False,
    }
    families = trial["candidate_families"]
    if families == ["statistical"]:
        receipt.update(status="HEALTH_BASELINE_ONLY", reason="EXTERNAL_HEALTH_BASELINE")
        return None, receipt

    if trial["task_type"] == "anomaly_detection":
        if families != ["isolation_forest"]:
            receipt["reason"] = "INDUSTRIAL_SINGLE_PRESET_ISOLATION_FOREST_REQUIRED"
        elif len(table) < 2:
            receipt["reason"] = "INDUSTRIAL_INSUFFICIENT_NORMAL_RECORDS"
        if receipt["reason"]:
            return None, receipt
        receipt["selection_method"] = "PRESET_NORMAL_ONLY_NO_RANKING"
        pipeline = {
            "pipeline_id": "preset_isolation_forest",
            "algorithm_family": "isolation_forest",
            "input_channels": list(channels),
            "preprocessing": "identity",
            "hyperparameters": {"n_estimators": 40},
        }
    else:
        study = propose_pipeline_study(equipment, train, trial)
        receipt.update(_selection_objective(study, train, trial, fault_sensitive))
        receipt.update(
            selection_method="SOURCE_TRAIN_GROUP_OOF",
            study_sha256=study["study_sha256"],
            unsupported_provider_families=study["unsupported_provider_families"],
            reason=_screen(study, train, trial),
        )
        if receipt["reason"]:
            return None, receipt

    provider = _SklearnProvider() if backend == "sklearn" else _torch_like_provider()
    if trial["task_type"] == "classification":
        report = evaluate_pipeline_study(
            study, equipment, train, trial, features, provider=provider,
            fault_sensitive=fault_sensitive,
        )
        winner = report["shortlist"][0]
        pipeline = next(p for p in study["pipeline_designs"] if p["pipeline_id"] == winner)
        receipt.update(source_oof=report, actual_fit_calls=report["actual_fit_calls"])

    predictor, refit = _refit(equipment, train, trial, table, pipeline, provider)
    receipt.update(
        status="FITTED", provider=refit["provider"], provider_version=provider.__version__,
        actual_fit_calls=receipt["actual_fit_calls"] + refit["train_fit_calls"],
        selected_pipeline=deepcopy(pipeline), refit=refit,
    )
    return predictor, receipt
