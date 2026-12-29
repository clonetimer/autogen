"""Steward-side acceptance of an offline redesign on a common validation set.

The update workflow binds the actual held-out records. This module checks
their counts and evaluates two endpoints independently on the same groups.
It does not train, activate, or approve a model for production.
"""
from __future__ import annotations

from ..industrial_contracts.contracts import IDENT
from .evaluation import _ratio
from .telemetry import MAX_WINDOWS, require

_ENDPOINTS = ("model", "single_window_health")
_COUNTS = ("tp", "tn", "fp", "fn", "unknown_healthy", "unknown_fault")
_LIMITS = ("min_recall", "max_false_alarm", "max_regression")


def validate_policy(policy):
    """Copy a complete policy before any held-out observations are read."""
    require(isinstance(policy, dict) and set(policy) == {"min_devices", *_LIMITS},
            "GATE_POLICY_FIELDS")
    require(type(policy["min_devices"]) is int and policy["min_devices"] >= 1,
            "GATE_MIN_DEVICES")
    for field in _LIMITS:
        value = policy[field]
        require(type(value) in (int, float) and 0 <= value <= 1, "GATE_" + field.upper())
    return dict(policy)


def _summarize(counts):
    faults = counts["tp"] + counts["fn"]
    healthy = counts["tn"] + counts["fp"]
    records = sum(counts.values())
    return {
        **counts, "records": records,
        "coverage": _ratio(faults + healthy, records),
        "fault_recall_on_scored": _ratio(counts["tp"], faults),
        "faults_detected_over_all_faults": _ratio(counts["tp"], faults + counts["unknown_fault"]),
        "false_alarm_fraction_on_scored": _ratio(counts["fp"], healthy),
    }


def _check(metrics):
    require(isinstance(metrics, dict) and all(
        type(metrics.get(k)) is int and 0 <= metrics[k] <= MAX_WINDOWS
        for k in (*_COUNTS, "records")
    ) and metrics["records"] > 0, "GATE_COUNTS")
    expected = _summarize({k: metrics[k] for k in _COUNTS})
    for key, value in expected.items():
        require(key in metrics and (metrics[key] is None if value is None else
                type(metrics[key]) in (float, int) and metrics[key] == value),
                "GATE_INCONSISTENT_METRICS")
    return expected


def _population(metrics):
    return (metrics["tp"] + metrics["fn"] + metrics["unknown_fault"],
            metrics["tn"] + metrics["fp"] + metrics["unknown_healthy"])


def _sum(rows):
    return _summarize({k: sum(row[k] for row in rows) for k in _COUNTS})


def _index(report):
    require(isinstance(report, dict)
            and report.get("schema") == "phm.autogen.industrial-validation.v1"
            and report.get("scope") == "HELD_OUT_RECORDS_ONLY"
            and isinstance(report.get("aggregate"), dict)
            and isinstance(report.get("groups"), list)
            and type(report.get("verified_validation_csv_count")) is int
            and 0 < len(report["groups"]) <= report["verified_validation_csv_count"] <= MAX_WINDOWS,
            "GATE_VALIDATION_REPORT")
    groups = {}
    for group in report["groups"]:
        require(isinstance(group, dict), "GATE_GROUP")
        key = (group.get("physical_id"), group.get("environment_id"))
        require(all(isinstance(x, str) and IDENT.fullmatch(x) for x in key)
                and key not in groups, "GATE_INVALID_OR_DUPLICATE_GROUP")
        pair = {endpoint: _check(group.get(endpoint)) for endpoint in _ENDPOINTS}
        require(_population(pair["model"]) == _population(pair["single_window_health"]),
                "GATE_ENDPOINT_POPULATION_MISMATCH")
        groups[key] = pair
    for endpoint in _ENDPOINTS:
        total = _check(report["aggregate"].get(endpoint))
        require(total["records"] == report["verified_validation_csv_count"]
                and total == _sum([g[endpoint] for g in groups.values()]),
                "GATE_AGGREGATE_MISMATCH")
    return groups


def _judge(old, new, policy, *, shared=None):
    """Judge absolute limits on all rows, regression only on paired populations."""
    reasons = []
    faults, healthy = _population(new)
    if not faults or not healthy:
        reasons.append("BOTH_LABELS_REQUIRED")
    if new["coverage"] != 1:
        reasons.append("INCOMPLETE_COVERAGE")
    if not reasons:
        if new["fault_recall_on_scored"] < policy["min_recall"]:
            reasons.append("LOW_RECALL")
        if new["false_alarm_fraction_on_scored"] > policy["max_false_alarm"]:
            reasons.append("HIGH_FALSE_ALARM")

    baseline, challenger = old, new
    if old is None:
        basis = "INITIAL"
    elif old["coverage"] == 0:
        basis = "COVERAGE_EXTENSION" if new["coverage"] == 1 else "NO_BASELINE_COVERAGE"
    elif old["coverage"] == 1:
        basis = "SAME_POPULATION"
    elif shared is not None:
        # Never compare the full new population to a different old mix.
        basis = "SHARED_GROUPS_ONLY"
        baseline, challenger = shared
    else:
        # Aggregate confusion counts cannot identify a partially scored
        # subset within one group. A paired comparison would be unsound.
        basis = "PARTIAL_INCUMBENT"
        reasons.append("PARTIAL_INCUMBENT_COVERAGE")

    delta = None
    if baseline and baseline["coverage"] == challenger["coverage"] == 1:
        faults, healthy = _population(challenger)
        if faults and healthy:
            # Subtract counts before division to avoid rejecting an exact
            # percentage-point boundary due to float subtraction.
            recall = (challenger["tp"] - baseline["tp"]) / faults
            false_alarm = (challenger["fp"] - baseline["fp"]) / healthy
            delta = {"records": challenger["records"], "recall": recall,
                     "false_alarm": false_alarm}
            if recall < -policy["max_regression"]:
                reasons.append("RECALL_REGRESSION")
            if false_alarm > policy["max_regression"]:
                reasons.append("FALSE_ALARM_REGRESSION")

    return {
        "passed": not reasons, "reasons": reasons, "basis": basis,
        "incumbent": old, "candidate": new, "delta": delta,
    }


def evaluate_gate(incumbent, candidate, policy):
    """Return a decision or reject inconsistent evidence via ContractRejected.

    A first design needs no incumbent. A completely uncovered group may be
    added on absolute merit. Every candidate group must have both classes
    and full coverage, including those that the incumbent could not score.
    """
    policy = validate_policy(policy)
    current = _index(candidate)
    previous = _index(incumbent) if incumbent is not None else {}
    if previous:
        require(incumbent.get("target") == candidate.get("target")
                and current.keys() == previous.keys(), "GATE_GROUP_MISMATCH")
        for key in current:
            require(_population(current[key]["model"]) == _population(previous[key]["model"]),
                    "GATE_POPULATION_MISMATCH")

    devices = len({key[0] for key in current})
    reasons = [] if devices >= policy["min_devices"] else ["INSUFFICIENT_DEVICES"]
    groups = []
    for key in sorted(current):
        device, environment = key
        row = {"physical_id": device, "environment_id": environment}
        for name in _ENDPOINTS:
            old = previous[key][name] if previous else None
            row[name] = _judge(old, current[key][name], policy)
            reasons.extend(f"{device}/{environment}/{name}/{why}" for why in row[name]["reasons"])
        groups.append(row)

    aggregate = {}
    for name in _ENDPOINTS:
        common = [key for key in previous if previous[key][name]["coverage"] == 1]
        shared = None
        if common and len(common) < len(previous):
            shared = tuple(_sum([data[k][name] for k in common]) for data in (previous, current))
        old = _sum([g[name] for g in previous.values()]) if previous else None
        new = _sum([g[name] for g in current.values()])
        aggregate[name] = _judge(old, new, policy, shared=shared)
        reasons.extend(f"aggregate/{name}/{why}" for why in aggregate[name]["reasons"])

    return {
        "schema": "phm.autogen.update-gate.v1", "policy": policy, "devices": devices,
        "passed": not reasons, "reasons": reasons, "groups": groups, "aggregate": aggregate,
        "production_approved": False,
    }
