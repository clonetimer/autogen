"""Design both diagnostic and health models without opening protected roles."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from ..industrial_contracts import compile_source_plan
from ..industrial_contracts.contracts import _fingerprint
from ..industrial_contracts.design_engine import MAX_SOURCE_FITS
from ..industrial_contracts.json_io import read_json
from .health_design import select_health
from .telemetry import require
from .waveform import fit_options
from .workflow import Monitor


def _diagnostic_summary(partition):
    # Exclude observed run times so that a saved recipe can be checked on reload.
    summary = {k: partition.get(k) for k in (
        "context", "status", "reason", "selection_method", "selection_objective",
        "provider", "provider_version", "selected_pipeline", "actual_fit_calls",
    )}
    study = partition["source_oof"] or {}
    summary["candidates"] = [
        {k: v for k, v in item.items() if k not in (
            "preprocessor_fit_audit", "sum_observed_fit_seconds", "endpoint_groups")}
        for item in study.get("candidates", [])
    ]
    summary["shortlist"] = study.get("shortlist", [])
    return summary


def design_project(project, *, backend=None, localization="builtin", covariance=False, neural=None):
    """Design from TRAIN. Pass neural={} to opt into bounded CPU waveform search."""
    return _design_project(project, localization=localization, covariance=covariance,
                           **fit_options(backend, neural))


def _design_project(project, *, backend, localization, covariance, neural=None,
                    restored=None, parent=None, new_devices=None, routes=None, unlabeled=None):
    """Return the TRAIN-only Monitor and its reproducible dual-design receipt.

    The source budget includes the winning refit. When the fleet grows, remove
    lower-priority alternatives before scoring, never based on validation labels.
    If even one trial per family would exceed budget, retain the explicit abstention.
    """
    root = Path(project)
    equipment, train, trial, policy = [read_json(root / f"{name}.json")
                                       for name in ("equipment", "train", "trial", "monitor")]
    compile_source_plan(equipment, train, trial)
    require(trial["validation_target"] != "unseen_environment",
            "AUTODESIGN_REQUIRES_KNOWN_ENVIRONMENTS")
    require(len(trial["labels"]) == 2, "AUTODESIGN_BINARY_TASK")
    devices = {r["physical_id"] for r in train["records"]}
    supervised = trial["task_type"] == "classification"
    budget = trial["budget"]["max_trials"]
    effective = deepcopy(trial)
    if neural is None and supervised and trial["validation_target"] == "unseen_physical_device":
        allowed = (MAX_SOURCE_FITS - 1) // len(devices)
        if allowed >= len(trial["candidate_families"]):
            effective["budget"]["max_trials"] = min(budget, allowed)
    waveform = (dict(config=neural, parent=parent, new_devices=new_devices, restored=restored,
                     routes=routes, unlabeled=unlabeled)
                if neural is not None else None)
    monitor = Monitor(equipment, train, effective, policy, root / "train",
                      backend=backend, localization=localization, covariance=covariance,
                      fault_sensitive=supervised, _waveform=waveform)
    fit = monitor._receipt
    health = select_health(monitor)
    report = {
        "schema": "phm.autogen.industrial-autodesign.v1", "scope": "TRAIN_ONLY",
        "design_sha256": fit["design_sha256"], "input_trial_sha256": _fingerprint(trial),
        "requested_trials": budget, "effective_trials": effective["budget"]["max_trials"],
        "diagnosis": [_diagnostic_summary(m) for m in fit["models"]],
        "diagnostic_fit_calls": fit["total_estimator_fit_calls"],
        "health_design": health, "health_selection_fit_calls": health["actual_fit_calls"],
        "covariance_reference_fit_calls": fit["covariance_reference_fit_calls"],
        "independent_validation": False, "production_approved": False,
    }
    if monitor._neural is not None:
        report["neural"] = deepcopy(monitor._neural)
        study = report["neural"]["study"]
        report["effective_trials"] = 1 if "selected_strategy" in study else len(study["candidates"])
    return monitor, {**report, "selection_sha256": _fingerprint(report)}
