"""Replay a fixed health rule on DOR's derived hydraulic pump cycles.

Run with PYTHONPATH=src and --fixture /path/to/DOR/examples/hydraulic_pump.
Uses the original train/val partitions and global reference. Cycles have
neither authenticated device identities nor a usable UTC timeline here.
--compare-supervised adds a post-hoc fixed RF after the health baseline
was already reviewed on val. This comparison is not a blind evaluation.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from hashlib import sha256
from io import StringIO
import json
from math import isfinite
from pathlib import Path
from typing import NamedTuple

from phm_design.industrial.health import fit_reference, score_health
from phm_design.industrial_contracts import ContractRejected


# Exact snapshots, including line endings. Never follow arbitrary manifest paths.
DOR_COMMIT = "604fea653fb9f3f640ac2693496fff24d5dcd097"
MANIFEST_SHA = "7df8ef2a5e080e4b71ceb41315b3eb4adb95aab0dd1291a167356dbd90632533"
COLUMNS = ("PS1__mean", "PS2__mean", "FS1__mean", "FS2__mean", "EPS1__mean", "VS1__rms")
PEAK_Z_LIMIT = 5.0
SCALE_FLOOR = 1e-8


class Cycle(NamedTuple):
    sample_id: str
    row_id: str
    group: str
    label: str
    features: dict


def read_snapshot(fixture):
    root = Path(fixture)
    manifest_bytes = (root / "dataset_manifest.json").read_bytes()
    if sha256(manifest_bytes).hexdigest() != MANIFEST_SHA:
        raise ContractRejected("PUMP_MANIFEST_SHA256_MISMATCH")
    manifest = json.loads(manifest_bytes)
    raw = (root / "hydraulic_pump_features.csv").read_bytes()
    if sha256(raw).hexdigest() != manifest["data"]["sha256"]:
        raise ContractRejected("PUMP_SOURCE_SHA256_MISMATCH")
    return raw, manifest


def read_cycles(raw, manifest, *, selected, healthy_only):
    """Check identity/group separation across all splits, extract only requested data."""
    reader = csv.DictReader(StringIO(raw.decode("utf-8"), newline=""), strict=True)
    header = reader.fieldnames or []
    required = {"sample_id", "row_id", "split_group", "split", "fault_label", *COLUMNS}
    if len(set(header)) != len(header) or not required.issubset(header):
        raise ContractRejected("PUMP_COLUMNS_INVALID")

    supervision = manifest["supervision"]
    normal = supervision["normal_label"]
    seen_ids, seen_rows, groups, counts = set(), set(), {}, Counter()
    cycles = {name: [] for name in selected}
    for row in reader:
        split, group = row["split"], row["split_group"]
        sample_id, row_id = row["sample_id"], row["row_id"]
        if (None in row or not group or not sample_id or not row_id
                or split not in ("train", "val", "cal", "test")):
            raise ContractRejected("PUMP_INVALID_ROW")
        if sample_id in seen_ids or row_id in seen_rows:
            raise ContractRejected("PUMP_DUPLICATE_CYCLE")
        seen_ids.add(sample_id)
        seen_rows.add(row_id)
        if groups.setdefault(group, split) != split:
            raise ContractRejected("PUMP_GROUP_CROSSES_SPLITS")
        counts[split] += 1
        if split not in cycles:
            continue
        label = row["fault_label"]
        if label not in supervision["class_frame"]:
            raise ContractRejected("PUMP_UNKNOWN_LABEL")
        if split in healthy_only and label != normal:
            continue
        try:
            features = {key: float(row[key]) for key in COLUMNS}
        except (ValueError, TypeError) as exc:
            raise ContractRejected("PUMP_INVALID_SENSOR") from exc
        if not all(map(isfinite, features.values())):
            raise ContractRejected("PUMP_INVALID_SENSOR")
        cycles[split].append(Cycle(sample_id, row_id, group, label, features))

    if len(seen_ids) != manifest["data"]["row_count"]:
        raise ContractRejected("PUMP_INCOMPLETE_PARTITIONS")
    return cycles, counts, Counter(groups.values())


def _partitions(raw, manifest, *, include_fault_train):
    cycles, counts, groups = read_cycles(
        raw, manifest, selected=("train", "val"),
        healthy_only=() if include_fault_train else ("train",))
    normal = manifest["supervision"]["normal_label"]
    train = [c.features for c in cycles["train"]]
    train_faults = [c.label != normal for c in cycles["train"]]
    validation = [c.features for c in cycles["val"]]
    truth = [c.label != normal for c in cycles["val"]]
    if set(truth) != {True, False}:
        raise ContractRejected("PUMP_INCOMPLETE_PARTITIONS")
    fingerprints = {tuple(row.values()) for row in train}
    if any(tuple(row.values()) in fingerprints for row in validation):
        raise ContractRejected("PUMP_TRAIN_FEATURES_REUSED_IN_VALIDATION")
    return train, train_faults, validation, truth, counts, groups


def _metrics(flagged, truth):
    tp = sum(hit and fault for hit, fault in zip(flagged, truth, strict=True))
    fp = sum(flagged) - tp
    faults = sum(truth)
    healthy = len(truth) - faults
    return {"split": "val", "tp": tp, "fp": fp, "fn": faults - tp, "tn": healthy - fp,
            "fault_recall": tp / faults, "false_alarm_fraction": fp / healthy}


def fit_forest(train, train_faults):
    """One fixed classifier. No R96 search or reuse of the health decisions."""
    try:
        from sklearn import __version__ as sklearn_version
        from sklearn.ensemble import RandomForestClassifier
    except ImportError as exc:
        raise ContractRejected("PUMP_SUPERVISED_REQUIRES_SKLEARN") from exc

    if set(train_faults) != {True, False}:
        raise ContractRejected("PUMP_SUPERVISED_TRAIN_REQUIRES_BOTH_CLASSES")
    options = {"n_estimators": 40, "random_state": 42, "n_jobs": 1}
    model = RandomForestClassifier(**options)
    model.fit([[row[c] for c in COLUMNS] for row in train], train_faults)
    return model, options, sklearn_version


def _supervised(train, train_faults, validation, truth):
    model, options, sklearn_version = fit_forest(train, train_faults)
    flagged = model.predict([[row[c] for c in COLUMNS] for row in validation]).tolist()
    return {
        "scope": "POST_HOC_AFTER_HEALTH_VAL_REVIEW",
        "blind_evaluation": False,
        "r96_search_used": False,
        "model": "RandomForestClassifier",
        "sklearn_version": sklearn_version,
        "options": options,
        "training": {"split": "train", "cycles": len(train), "faults": sum(train_faults)},
        "validation": _metrics(flagged, truth),
    }


def replay(fixture, *, compare_supervised=False):
    """No fitting on val. No threshold, context or feature sweep."""
    raw, manifest = read_snapshot(fixture)
    train, train_faults, validation, truth, counts, groups = _partitions(
        raw, manifest, include_fault_train=compare_supervised)
    reference = [row for row, fault in zip(train, train_faults, strict=True) if not fault]
    state = fit_reference(reference, {channel: SCALE_FLOOR for channel in COLUMNS})
    flagged = [score_health(state, row)["peak_z"] >= PEAK_Z_LIMIT for row in validation]
    report = {
        "schema": "phm.autogen.dor-pump-replay.v1",
        "scope": "DERIVED_CYCLES_VALIDATION_ONLY",
        "dataset_id": manifest["dataset_id"],
        "dor_commit": DOR_COMMIT,
        "manifest_sha256": MANIFEST_SHA,
        "csv_sha256": manifest["data"]["sha256"],
        "cycles_by_split": dict(counts),
        "disjoint_condition_groups_by_split": dict(groups),
        "columns": list(COLUMNS),
        "reference": {"split": "train", "normal_label": manifest["supervision"]["normal_label"],
                      "cycles": len(reference), "scope": "global", "scale_floor": SCALE_FLOOR},
        "decision": {"peak_z_gte": PEAK_Z_LIMIT, "unit": "single_cycle"},
        "validation": _metrics(flagged, truth),
        "calibration_or_test_values_used": False,
        "independent_physical_devices_verified": False,
        "production_qualified": False,
    }
    if compare_supervised:
        report["exploratory_supervised"] = _supervised(train, train_faults, validation, truth)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--compare-supervised", action="store_true",
                        help="Also run a post-hoc fixed pump classifier on the same val split")
    parser.add_argument("--output", type=Path, help="New JSON file (default stdout)")
    args = parser.parse_args(argv)
    try:
        data = replay(args.fixture, compare_supervised=args.compare_supervised)
        report = json.dumps(data, sort_keys=True, indent=2, allow_nan=False)
        if args.output is None:
            print(report)
        else:
            with args.output.open("x", encoding="utf-8") as out:
                out.write(report + "\n")
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
