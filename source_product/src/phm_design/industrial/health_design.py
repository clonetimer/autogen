"""Select a deviation score from TRAIN only, before threshold calibration."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict
from fractions import Fraction

from ..industrial_contracts.contracts import _fingerprint
from ..industrial_contracts.design_engine import MAX_SOURCE_FITS
from .calibration import fit_scorer
from .telemetry import require


_METHODS = ("peak_z", "knn")  # Prefer the simpler reference on exact ties.


def _auc(normal, faults):
    """Within-group ROC AUC, counting ties as half without a pair matrix."""
    ordered = sorted(normal)
    wins = ties = 0
    for score in faults:
        left = bisect_left(ordered, score)
        wins += left
        ties += bisect_right(ordered, score) - left
    pairs = len(normal) * len(faults)
    auc = Fraction(2 * wins + ties, 2 * pairs)
    return auc, {"auc": float(auc), "wins": wins, "ties": ties, "pairs": pairs}


def _plan(groups, healthy):
    """Check every fold before fitting. Never rank only the easiest groups."""
    folds, audit = [], []
    for (environment, device), rows in sorted(groups.items()):
        peers = [r for (env, asset), subset in groups.items()
                 if env == environment and asset != device
                 for r in subset if r["label"] == healthy]
        peers_count = len({r["physical_id"] for r in peers})
        fit_ids = sorted(r["record_id"] for r in peers)
        normal = sorted(r["record_id"] for r in rows if r["label"] == healthy)
        faults = sorted(r["record_id"] for r in rows if r["label"] != healthy)
        reason = None
        if not normal or not faults:
            reason = "HELD_GROUP_MISSING_CLASS"
        elif peers_count < 2 or len(peers) < 3:
            reason = "INSUFFICIENT_HEALTHY_PEERS"
        audit.append({
            "physical_id": device, "environment_id": environment,
            "fit_devices": peers_count, "fit_healthy": len(peers),
            "held_healthy": len(normal), "held_faults": len(faults),
            "fit_ids_sha256": _fingerprint(fit_ids),
            "held_ids_sha256": _fingerprint(normal + faults),
            "reason": reason, "scores": {},
        })
        folds.append((fit_ids, normal, faults))
    return folds, audit


def select_health(monitor):
    """Choose one score across contexts, each with its own healthy reference.

    Only binary, physical-device holdout studies can rank alternatives. The
    resulting AUCs describe internal discrimination, not calibrated alarms or
    independent test performance. This operation never binds a threshold.
    """
    trial, train = monitor._trial, monitor._train
    rows = train["records"]
    require(rows and all(r["role"] == "TRAIN" for r in rows), "HEALTH_DESIGN_TRAIN_ONLY")
    receipt = {
        "schema": "phm.autogen.health-design.v1",
        "status": "PRESET", "method": "peak_z", "reason": None,
        "scope": "TRAIN_ONLY", "independent_validation": False,
        "train_sha256": _fingerprint(train), "fit_limit": MAX_SOURCE_FITS,
        "planned_fit_calls": 0, "actual_fit_calls": 0,
        "groups": [], "candidates": [],
    }
    if (monitor._temporal or train["split_protocol"]["mode"] != "physical_group"
            or trial["validation_target"] != "unseen_physical_device"):
        return {**receipt, "reason": "REQUIRES_PHYSICAL_DEVICE_HOLDOUT"}
    if trial["task_type"] != "classification" or len(trial["labels"]) != 2:
        return {**receipt, "reason": "REQUIRES_BINARY_CLASSIFICATION"}

    groups = defaultdict(list)
    for row in rows:
        require(row["label"] in trial["labels"], "HEALTH_DESIGN_LABEL")
        groups[row["environment_id"], row["physical_id"]].append(row)
    receipt["planned_fit_calls"] = len(groups) * len(_METHODS)
    if receipt["planned_fit_calls"] > MAX_SOURCE_FITS:
        return {**receipt, "reason": "HEALTH_DESIGN_FIT_LIMIT"}
    folds, receipt["groups"] = _plan(groups, trial["healthy_label"])
    if any(group["reason"] for group in receipt["groups"]):
        return {**receipt, "reason": "INCOMPLETE_FOLD_COVERAGE"}

    features = monitor._training_features
    require(len(features) == len(rows) and set(features) == {r["record_id"] for r in rows},
            "HEALTH_DESIGN_FEATURE_IDS")
    # Refitting includes median and MAD, even when the method is unchanged.
    rankings = []
    for method in _METHODS:
        aucs = []
        for (fit_ids, normal, faults), audit in zip(folds, receipt["groups"], strict=True):
            score = fit_scorer([features[i] for i in fit_ids],
                               monitor._policy["scale_floor"], method)
            receipt["actual_fit_calls"] += 1
            values = score([features[i] for i in normal + faults])
            require(len(values) == len(normal) + len(faults)
                    and all(type(v) in (float, int) and 0 <= v <= 1e24 for v in values),
                    "HEALTH_DESIGN_INVALID_SCORES")
            auc, evidence = _auc(values[:len(normal)], values[len(normal):])
            aucs.append(auc)
            audit["scores"][method] = evidence
        rankings.append((min(aucs), sum(aucs) / len(aucs), method))

    # Fractions keep exact rank ties stable even with different group sizes.
    rankings.sort(key=lambda item: (item[0], item[1]), reverse=True)
    receipt["candidates"] = [
        {"method": method, "worst_group_auc": float(worst),
         "macro_auc": float(macro), "actual_fit_calls": len(folds)}
        for worst, macro, method in rankings
    ]
    receipt.update(status="RANKED", method=rankings[0][2])
    return receipt
