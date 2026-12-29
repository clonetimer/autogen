"""Evaluate fixed pump rules on exactly one existing DOR split.

Fit on train, calibrate on confirmed pump-normal cal rows, then score val
or test. The single-cycle calibration is descriptive: repeated cycles from
the same operating condition are not independent calibration groups.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

from phm_design.industrial.calibration import assess, fit_cutoff, fit_scorer
from phm_design.industrial_contracts import ContractRejected
from phm_design.industrial_contracts.contracts import _fingerprint

if __package__:
    from . import replay_dor_pump as source
else:
    import replay_dor_pump as source


ALPHA = 0.10
METHODS = ("peak_z", "knn")


def _ratio(n, d):
    return n / d if d else None


def _metrics(pairs):
    # Unknowns never become correct rejections or confirmed misses.
    tp = sum(y != "0" and flag is True for y, flag in pairs)
    tn = sum(y == "0" and flag is False for y, flag in pairs)
    fp = sum(y == "0" and flag is True for y, flag in pairs)
    fn = sum(y != "0" and flag is False for y, flag in pairs)
    state_metrics = {}
    for label in ("1", "2"):
        values = [flag for y, flag in pairs if y == label]
        hits, misses = values.count(True), values.count(False)
        state_metrics[label] = {
            "tp": hits, "fn": misses, "unknown": values.count(None),
            "recall": _ratio(hits, hits + misses),
        }
    return {
        "records": len(pairs), "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "unknown_healthy": pairs.count(("0", None)),
        "unknown_fault": sum(v["unknown"] for v in state_metrics.values()),
        "coverage": _ratio(tp + tn + fp + fn, len(pairs)),
        "fault_recall": _ratio(tp, tp + fn),
        "false_alarm_fraction": _ratio(fp, fp + tn),
        "by_fault_state": state_metrics,
    }


def _summary(cycles, flags, status="READY"):
    grouped = defaultdict(list)
    pairs = []
    for cycle, flag in zip(cycles, flags, strict=True):
        pair = (cycle.label, flag)
        pairs.append(pair)
        grouped[cycle.group].append(pair)
    return {
        "status": status,
        "overall": _metrics(pairs),
        "by_group": {g: _metrics(v) for g, v in sorted(grouped.items())},
    }


def _fingerprints(cycles):
    return {tuple(c.features[k] for k in source.COLUMNS) for c in cycles}


def _cut_summary(cut):
    return {k: cut[k] for k in ("status", "n", "rank", "threshold")} | {
        "scores_sha256": _fingerprint(cut["sorted_scores"]),
    }


def _freeze(train, cal):
    reference = [c.features for c in train if c.label == "0"]
    forest, options, version = source.fit_forest(
        [c.features for c in train], [c.label != "0" for c in train])
    floors = {c: source.SCALE_FLOOR for c in source.COLUMNS}
    scorers, cutoffs, group_cutoffs = {}, {}, {}
    for name in METHODS:
        scorer = fit_scorer(reference, floors, name)
        scores = scorer([c.features for c in cal])
        maxima = {}
        for cycle, score in zip(cal, scores, strict=True):
            maxima[cycle.group] = max(maxima.get(cycle.group, score), score)
        scorers[name] = scorer
        cutoffs[name] = fit_cutoff(scores, alpha=ALPHA)
        group_cutoffs[name] = fit_cutoff(list(maxima.values()), alpha=ALPHA)
    design = {
        "schema": "phm.autogen.pump-design.v1",
        "feature_columns": list(source.COLUMNS),
        "train_sha256": _fingerprint(train), "healthy_cal_sha256": _fingerprint(cal),
        "train_count": len(train), "healthy_train_count": len(reference),
        "healthy_cal_count": len(cal), "scope": "GLOBAL_PUMP_NORMAL_REFERENCE",
        "fixed_peak_z_gte": source.PEAK_Z_LIMIT, "scale_floor": source.SCALE_FLOOR,
        "knn": "THIRD_EUCLIDEAN_NEIGHBOR_ROBUST_TRAIN_SCALING",
        "alpha": ALPHA, "calibrated_comparison": "STRICT_GREATER_THAN",
        "cycle_cutoffs": {k: _cut_summary(v) for k, v in cutoffs.items()},
        "group_max_cutoffs": {k: _cut_summary(v) for k, v in group_cutoffs.items()},
        "random_forest": {"options": options, "sklearn_version": version,
                          "uses_fault_labels": True, "r96_search_used": False},
    }
    return design, forest, scorers, cutoffs, group_cutoffs


def evaluate(fixture, *, split):
    """Compute the fixed comparison without choosing a winning rule."""
    if split not in ("val", "test"):
        raise ContractRejected("PUMP_EXPECTED_VAL_OR_TEST")
    raw, manifest = source.read_snapshot(fixture)
    supervision = manifest["supervision"]
    if (supervision["normal_label"] != "0"
            or set(supervision["class_frame"]) != {"0", "1", "2"}):
        raise ContractRejected("PUMP_CLASS_FRAME_MISMATCH")
    parts, counts, groups = source.read_cycles(
        raw, manifest, selected=("train", "cal"), healthy_only=("cal",))
    train, cal = parts["train"], parts["cal"]
    if not cal:
        raise ContractRejected("PUMP_NO_HEALTHY_CALIBRATION")
    fitted_values, calibrated_values = _fingerprints(train), _fingerprints(cal)
    if fitted_values & calibrated_values:
        raise ContractRejected("PUMP_TRAIN_FEATURES_REUSED_IN_CALIBRATION")
    design, forest, scorers, cutoffs, group_cutoffs = _freeze(train, cal)
    design_sha = _fingerprint(design)

    # On a shared file, wait until the complete design is frozen before
    # extracting any measurement or label from the selected evaluation split.
    held = source.read_cycles(raw, manifest, selected=(split,), healthy_only=())[0][split]
    if {c.label != "0" for c in held} != {True, False}:
        raise ContractRejected("PUMP_INCOMPLETE_PARTITIONS")
    if _fingerprints(held) & (fitted_values | calibrated_values):
        raise ContractRejected("PUMP_EVALUATION_REUSES_FEATURES")

    rows = [c.features for c in held]
    scores = {name: scorer(rows) for name, scorer in scorers.items()}
    methods = {"fixed_peak_z": _summary(
        held, [s >= source.PEAK_Z_LIMIT for s in scores["peak_z"]])}
    sensitivity = {}
    for name in METHODS:
        for target, cut in ((methods, cutoffs[name]), (sensitivity, group_cutoffs[name])):
            flags = [assess(cut, s)["alarm"] for s in scores[name]]
            target["calibrated_" + name] = _summary(held, flags, cut["status"])
    flags = forest.predict([[row[c] for c in source.COLUMNS] for row in rows]).tolist()
    methods["random_forest"] = _summary(held, flags)
    return {
        "schema": "phm.autogen.dor-pump-calibration.v1", "split": split,
        "dataset_id": manifest["dataset_id"], "dor_commit": source.DOR_COMMIT,
        "manifest_sha256": source.MANIFEST_SHA, "csv_sha256": manifest["data"]["sha256"],
        "cycles_by_split": dict(counts), "disjoint_condition_groups_by_split": dict(groups),
        "design": design, "design_sha256": design_sha,
        "methods": methods, "group_max_sensitivity": sensitivity,
        "group_max_scope": "CALIBRATE_ON_GROUP_MAXIMA_SCORE_SINGLE_CYCLES",
        "scope": "EXISTING_DERIVED_CYCLES_NO_NEW_BLIND_TEST",
        "cycle_independence_established": False, "blind_evaluation": False,
        "independent_physical_devices_verified": False, "production_qualified": False,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("PUMP_OUTPUT_ALREADY_EXISTS")
    try:
        report = evaluate(args.fixture, split=args.split)
        payload = json.dumps(report, sort_keys=True, indent=2, allow_nan=False)
        with args.output.open("x", encoding="utf-8", newline="\n") as out:
            out.write(payload + "\n")
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
