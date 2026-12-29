"""Steward-only evaluation. The estimator never receives the audit or labels."""
from __future__ import annotations

from collections import defaultdict

from ..industrial_contracts import validate_dataset
from ..industrial_contracts.contracts import _fingerprint
from .telemetry import load_records, require


def _ratio(n, d):
    return n / d if d else None


def _metrics(outcomes):
    counts = dict(tp=0, tn=0, fp=0, fn=0, unknown_fault=0, unknown_healthy=0)
    for fault, detected in outcomes:
        if detected is None:
            key = "unknown_fault" if fault else "unknown_healthy"
        elif fault:
            key = "tp" if detected else "fn"
        else:
            key = "fp" if detected else "tn"
        counts[key] += 1
    faults = counts["tp"] + counts["fn"]
    healthy = counts["tn"] + counts["fp"]
    return {
        **counts, "records": len(outcomes),
        "coverage": _ratio(faults + healthy, len(outcomes)),
        "fault_recall_on_scored": _ratio(counts["tp"], faults),
        "faults_detected_over_all_faults": _ratio(counts["tp"], faults + counts["unknown_fault"]),
        "false_alarm_fraction_on_scored": _ratio(counts["fp"], healthy),
    }


def _validated_windows(monitor, audit, directory):
    equipment, train, trial = monitor._equipment, monitor._train, monitor._trial
    result = validate_dataset(audit, equipment, trial)
    require(set(result["role_record_counts"]) == {"TRAIN", "VALIDATION"},
            "VALIDATION_ONLY_NO_CALIBRATION_OR_FINAL")
    source = [r for r in audit["records"] if r["role"] == "TRAIN"]
    require(_fingerprint({**audit, "records": source}) == _fingerprint(train),
            "AUDIT_TRAIN_MISMATCH")
    held = [r for r in audit["records"] if r["role"] == "VALIDATION"]
    require(all(r["label"] is not None for r in held), "VALIDATION_TRUTH_REQUIRED")
    if monitor._calibration:
        # Recheck all three roles together before any validation CSV is opened.
        validate_dataset({**audit, "records": monitor._protected["records"] + held},
                         equipment, trial)
    windows = load_records(directory, held, **monitor._params)
    require(monitor._protected_signals.isdisjoint(w.signal_sha256 for w in windows.values()),
            "VALIDATION_REUSES_PROTECTED_SIGNAL" if monitor._calibration
            else "VALIDATION_REUSES_TRAIN_SIGNAL")
    return result, held, windows


def evaluate(monitor, audit, directory):
    result, held, windows = _validated_windows(monitor, audit, directory)
    return _score_held(monitor, result, held, windows)


def _score_held(monitor, result, held, windows):
    """Only for already verified held-out rows, with a matching feature contract."""
    trial = monitor._trial
    # Do not connect independent recording windows into a fictitious timeline.
    by_context = defaultdict(list)
    for record in held:
        key = record["physical_id"], record["environment_id"]
        by_context[key].append(record)
    groups = []
    totals = {"model": [], "single_window_health": []}
    if monitor._calibration:
        totals["fixed_threshold_comparison"] = []
    for (asset, environment), subset in sorted(by_context.items()):
        features = [windows[r["record_id"]] for r in subset]
        query = dict(physical_id=asset, environment_id=environment)
        scores = monitor._score(query, features, independent=True)
        per_group = {name: [] for name in totals}
        for record, output in zip(subset, scores, strict=True):
            fault = record["label"] != trial["healthy_label"]
            prediction = output["model_prediction"]
            detected = (None if prediction is None else
                        prediction["predicted_label"] != trial["healthy_label"])
            deviation = (None if output["state"] == "UNKNOWN" else
                         output["state"] == "DEVIATION")
            if monitor._calibration:
                raw = output["health"]
                fixed = None if raw is None else raw["peak_z"] >= monitor._policy["alarm_z"]
                per_group["fixed_threshold_comparison"].append((fault, fixed))
            per_group["model"].append((fault, detected))
            per_group["single_window_health"].append((fault, deviation))
        for name in totals:
            totals[name].extend(per_group[name])
        groups.append({"physical_id": asset, "environment_id": environment,
                       **{k: _metrics(v) for k, v in per_group.items()}})
    return {
        "schema": "phm.autogen.industrial-validation.v1",
        "scope": "HELD_OUT_RECORDS_ONLY", "fit": monitor.receipt,
        "audit_sha256": result["dataset_sha256"],
        "target": result["evaluation_scope"], "verified_validation_csv_count": len(held),
        "groups": groups, "aggregate": {k: _metrics(v) for k, v in totals.items()},
        "localization_or_covariance_evaluated": False,
        "continuous_alarm_evaluated": False, "generalization_proven": False,
        "production_approved": False,
    }
