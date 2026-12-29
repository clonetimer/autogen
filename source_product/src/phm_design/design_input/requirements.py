"""Derive acquisition instructions from the contract before data collection."""
from __future__ import annotations

from collections import Counter, defaultdict
from fractions import Fraction
from math import ceil

from .samples import index_header


def requirements(c):
    task, inputs, lifecycle = c["task"], c["input"], c["lifecycle"]
    sequence = inputs["layout"] == "sequence"
    update = lifecycle["mode"] == "update"
    monitored = "monitor" in c
    headers = {"train.csv": index_header(c, "TRAIN")}
    out = dict(index_columns=headers, features=[ch["name"] for ch in inputs["channels"]],
               sample_interval="[start_utc,end_utc)", time_zone="UTC",
               required_source_files=["contract.json", "train.csv"])
    if sequence:
        out["signal"] = dict(path="signals/<record_id>.csv", rows=inputs["window_samples"],
                             columns=[inputs["time_field"], *out["features"]])
    if task["kind"] == "remaining_life":
        out["event_observed"] = {"0": "right_censored", "1": "failure"}
    if lifecycle.get("use_unlabeled"):
        headers["unlabeled.csv"] = index_header(c, "UNLABELED")
        out["required_source_files"].append("unlabeled.csv")
        out["earlier_unlabeled_windows_per_new_device"] = 2
    if c["data"]["split"] != "physical_group":
        return out
    if task["kind"] == "classification" and sequence and len(task["labels"]) == 2:
        out.update(min_train_devices=1 if update else 2, labels_per_train_device=task["labels"])
        if monitored:
            headers["calibration.csv"] = index_header(c, "CALIBRATION")
            headers["validation.csv"] = index_header(c, "VALIDATION")
            gate = dict(required_contract_fields=["acceptance"], required_files=["validation.csv"],
                        calibration="supplement_missing_contexts" if update else "required",
                        labels_per_validation_device_and_environment=task["labels"])
            if not update:
                gate["required_files"].append("calibration.csv")
            if "acceptance" in c:
                policy = c["acceptance"]
                gate.update(min_validation_devices_per_environment=policy["min_devices"],
                            min_calibration_devices_per_environment=ceil(
                                1 / Fraction(str(policy["alpha"]))) - 1)
            out["version_review"] = gate
    elif not sequence and task["kind"] in ("classification", "regression"):
        out["min_train_devices"] = 2
        if task["kind"] == "classification":
            out["min_train_devices_per_class"] = 2
    if monitored:
        out["healthy_reference_per_environment"] = dict(min_devices=2, min_windows=3)
    return out


def coverage(c, rows):
    """Report only the submitted TRAIN batch, never any held-out label counts."""
    by_device = defaultdict(Counter)
    for r in rows:
        by_device[r["physical_id"]][r["label"]] += 1
    result = dict(devices=len(by_device), environments=len({r["environment_id"] for r in rows}))
    if c["task"]["kind"] in ("classification", "anomaly_detection"):
        support = Counter(label for labels in by_device.values() for label in labels)
        result["devices_per_class"] = {k: support[k] for k in c["task"]["labels"]}
        if c["input"]["layout"] == "sequence" and c["task"]["kind"] == "classification":
            result["devices_missing_classes"] = {
                device: sorted(set(c["task"]["labels"]).difference(labels))
                for device, labels in sorted(by_device.items()) if len(labels) < len(c["task"]["labels"])}
    if c["task"]["kind"] == "remaining_life":
        result["failures"] = sum(r["event_observed"] for r in rows)
        result["right_censored"] = len(rows) - result["failures"]
    return result
