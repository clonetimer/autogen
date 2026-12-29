"""Paired raw-classifier audit of a strategy frozen before opening VALIDATION."""
from __future__ import annotations

from collections import defaultdict

from ..industrial_contracts.contracts import _fingerprint
from .evaluation import _metrics, _ratio
from .gates import validate_policy
from .telemetry import require

_STRATEGIES = ("source_only", "scratch", "frozen", "finetune", "pooled")
_BASELINES = ("source_only", "scratch")


def _summary(counts):
    tp, tn, fp, fn = (counts[k] for k in ("tp", "tn", "fp", "fn"))
    faults, healthy = tp + fn, tn + fp
    recall, fpr = _ratio(tp, faults), _ratio(fp, healthy)
    return {
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "records": faults + healthy, "faults": faults, "healthy": healthy,
        "recall": recall, "false_alarm": fpr,
        "balanced_accuracy": (recall + tn / healthy) / 2 if faults and healthy else None,
    }


def _total(groups, strategy):
    return _summary({k: sum(g["controls"][strategy][k] for g in groups)
                     for k in ("tp", "tn", "fp", "fn")})


def _compare(metrics, selected, limit, prefix, reasons, baselines=_BASELINES):
    candidate = metrics[selected]
    faults, healthy = candidate["faults"], candidate["healthy"]
    if not faults or not healthy:
        reasons.append(f"{prefix}/transfer/BOTH_LABELS_REQUIRED")
    result = {}
    for name in baselines:
        base = metrics[name]
        # Difference of counts preserves the exact policy boundary.
        recall = _ratio(candidate["tp"] - base["tp"], faults)
        alarm = _ratio(candidate["fp"] - base["fp"], healthy)
        result[name] = {
            "recall_delta": recall, "false_alarm_delta": alarm,
            "balanced_accuracy_delta": (recall - alarm) / 2 if faults and healthy else None,
        }
        if recall is not None and recall < -limit:
            reasons.append(f"{prefix}/transfer/{name}/RECALL_REGRESSION")
        if alarm is not None and alarm > limit:
            reasons.append(f"{prefix}/transfer/{name}/FALSE_ALARM_REGRESSION")
    return result


def audit_controls(controls, selected_strategy, trial, held, windows, target_environments, policy,
                   *, routes=None, adaptation=False):
    """Score pre-fitted controls on the same verified windows as the registry gate.

    The target population comprises *all* held devices in modes observed on
    incoming TRAIN devices, even when a mode also existed on the old fleet.
    Raw classifiers can extrapolate to a mode without a healthy reference.
    These predictions never change operational coverage or choose a strategy.
    """
    from .neural_fit import load_predictor

    limit = validate_policy(policy)["max_regression"]
    strategies = _STRATEGIES
    baselines = _BASELINES
    if adaptation:
        from .adaptation import STRATEGIES

        strategies = STRATEGIES
        baselines = (*_BASELINES, "aligned")
    require(type(controls) is dict and set(controls) == set(strategies)
            and selected_strategy in strategies, "TRANSFER_AUDIT_CONTROLS")
    require(type(target_environments) in (set, frozenset) and target_environments
            and all(type(e) is str for e in target_environments), "TRANSFER_AUDIT_TARGETS")
    require(held and len(held) == len(windows) and {r["record_id"] for r in held} == set(windows)
            and len(trial["labels"]) == 2 and trial["healthy_label"] in trial["labels"]
            and all(r["role"] == "VALIDATION" and r["label"] in trial["labels"] for r in held),
            "TRANSFER_AUDIT_EVIDENCE")
    predictors = {name: load_predictor(controls[name]) for name in strategies}
    require(all(a["spec"] == controls["source_only"]["spec"] for a in controls.values()),
            "TRANSFER_AUDIT_STRUCTURE")
    if routes is not None:
        require(target_environments == {routes["target"]} and
                routes["overrides"][routes["target"]] == controls[selected_strategy],
                "TRANSFER_AUDIT_ROUTES")
        fallback = load_predictor(routes["fallback"])
        other = {key: load_predictor(value) for key, value in routes["overrides"].items()
                 if key not in target_environments}
    contexts = defaultdict(list)
    for row in held:
        contexts[row["physical_id"], row["environment_id"]].append(row)

    groups, reasons = [], []
    for (device, environment), rows in sorted(contexts.items()):
        # Match the batches used by _score_held. Only waveforms reach the networks.
        x = [windows[r["record_id"]].values for r in rows]
        y = [r["label"] != trial["healthy_label"] for r in rows]
        target = environment in target_environments
        metrics = {}
        if routes is not None and not target:
            # An update in one operating mode leaves other classifiers in place.
            predictions = other.get(environment, fallback)(x)
            shared = _summary(_metrics(list(zip(y, predictions, strict=True))))
            metrics = {name: dict(shared) for name in strategies}
        else:
            for name, predict in predictors.items():
                outcomes = list(zip(y, predict(x), strict=True))
                metrics[name] = _summary(_metrics(outcomes))
        comparisons = (_compare(metrics, selected_strategy, limit, f"{device}/{environment}",
                                reasons, baselines) if target else {})
        groups.append({"physical_id": device, "environment_id": environment, "target": target,
                       "controls": metrics, "comparisons": comparisons})
    targets = [g for g in groups if g["target"]]
    others = [g for g in groups if not g["target"]]
    for missing in sorted(target_environments - {g["environment_id"] for g in targets}):
        reasons.append(f"{missing}/transfer/MISSING_TARGET_VALIDATION")
    summary = {
        name: {"artifact_sha256": controls[name]["artifact_sha256"],
               "all": _total(groups, name), "target": _total(targets, name),
               "other": _total(others, name)}
        for name in strategies
    }
    comparisons = _compare({name: item["target"] for name, item in summary.items()},
                           selected_strategy, limit, "target", reasons, baselines)
    return {
        "schema": "phm.autogen.transfer-audit.v1", "scope": "RAW_CLASSIFIERS_ON_VALIDATION",
        **({"routing": "TARGET_ENVIRONMENT_ONLY"} if routes else {}),
        "held_sha256": _fingerprint(held), "selected_strategy": selected_strategy,
        "target_environments": sorted(target_environments), "max_regression": limit,
        "controls": summary, "groups": groups, "comparisons": comparisons,
        "reasons": reasons, "passed": not reasons, "production_approved": False,
    }
