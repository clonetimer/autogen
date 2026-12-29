"""Append compatible devices without giving the fitting stage any evaluation rows.

This is a data-steward operation. The previous audit and its observations are
deliberately not imported. A registry must separately exclude historical audits.
"""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from ..industrial_contracts import compile_source_plan, validate_dataset
from ..industrial_contracts.contracts import (
    _canonical, _fingerprint, validate_calibration_dataset,
)
from ..industrial_contracts.json_io import read_json
from .telemetry import (
    MAX_VALUES, MAX_WINDOWS, _read, load_records, require, validate_monitor,
)


_ROLES = ("TRAIN", "CALIBRATION", "VALIDATION")


def _cards(root, names):
    return {name: read_json(root / f"{name}.json") for name in names}


def _records(dataset, train):
    require(isinstance(dataset, dict) and isinstance(dataset.get("records"), list)
            and _fingerprint({**dataset, "records": []}) == _fingerprint({**train, "records": []}),
            "INTAKE_DATASET_MISMATCH")
    return dataset["records"]


def _base(previous, source):
    cards = _cards(previous, ("equipment", "trial", "monitor", "train", "calibration"))
    equipment, trial, train = cards["equipment"], cards["trial"], cards["train"]
    compile_source_plan(equipment, train, trial)
    require(_fingerprint(read_json(source / "equipment.json")) == _fingerprint(equipment),
            "INTAKE_EQUIPMENT_CHANGED")
    require(trial["validation_target"] != "unseen_environment",
            "CALIBRATION_NEEDS_KNOWN_ENVIRONMENT")
    validate_calibration_dataset(cards["calibration"], equipment, trial)
    rows = _records(cards["calibration"], train)
    old = {role: [r for r in rows if r["role"] == role] for role in _ROLES}
    require(old["TRAIN"] == train["records"], "INTAKE_CALIBRATION_TRAIN_MISMATCH")
    return cards, old


def _merge(cards, old, increment):
    train, equipment, trial = cards["train"], cards["equipment"], cards["trial"]
    rows = _records(increment, train)
    require(all(isinstance(r, dict) and r.get("role") in _ROLES for r in rows),
            "INTAKE_INVALID_ROLE")
    added = {role: [r for r in rows if r["role"] == role] for role in _ROLES}
    require(added["TRAIN"] and added["VALIDATION"], "INTAKE_TRAIN_AND_VALIDATION_REQUIRED")
    combined = {role: old[role] + added[role] for role in _ROLES}
    source, cal, held = (combined[k] for k in _ROLES)
    merged = {**cards,
              "train": {**train, "records": source},
              "calibration": {**train, "records": source + cal},
              "audit": {**train, "records": source + held}}
    validate_calibration_dataset(merged["calibration"], equipment, trial)
    validate_dataset({**train, "records": source + cal + held}, equipment, trial)
    require(all(r["label"] is not None for r in source + held), "INTAKE_LABEL_REQUIRED")
    require(all(r["label"] == trial["healthy_label"] for r in cal),
            "CALIBRATION_CONFIRMED_HEALTHY_REQUIRED")
    devices = {r["physical_id"] for r in added["TRAIN"]}
    require(devices.isdisjoint(r["physical_id"] for r in old["TRAIN"] + old["CALIBRATION"]),
            "INTAKE_NEW_DEVICE_REQUIRED")
    policy = cards["monitor"]
    hz, _ = validate_monitor(equipment, trial, policy)
    params = dict(time_field=equipment["time_field"], channels=trial["input_channels"],
                  policy=policy, hz=hz)
    per_window = policy["window_samples"] * len(params["channels"])
    require(all(len(rows) <= MAX_WINDOWS and len(rows) * per_window <= MAX_VALUES
                for rows in combined.values()), "DATASET_SIZE")
    receipt = {
        "schema": "phm.autogen.industrial-intake.v1",
        "new_devices": sorted(devices),
        "added_records": {k: len(v) for k, v in added.items()},
        "total_records": {k: len(v) for k, v in combined.items()},
        "train_sha256": _fingerprint(merged["train"]),
        "increment_sha256": _fingerprint(increment),
        "model_fitted": False,
    }
    return merged, added, combined, params, receipt


def _verify(root, groups, params):
    seen = set()
    for role, rows in groups.items():
        windows = load_records(root / role.lower(), rows, **params)
        signals = {window.signal_sha256 for window in windows.values()}
        require(seen.isdisjoint(signals), "INTAKE_NORMALIZED_SIGNAL_CROSSES_ROLES")
        seen.update(signals)


@contextmanager
def _stage(output, cards):
    """Publish only a complete new directory, on the destination filesystem."""
    require(not output.exists() and not output.is_symlink(), "INTAKE_OUTPUT_EXISTS")
    with TemporaryDirectory(prefix=".intake-", dir=output.parent) as tmp:
        stage = Path(tmp) / "project"
        stage.mkdir()
        for name, card in cards.items():
            path = stage / (name + ".json")
            path.write_bytes((_canonical(card) + "\n").encode("utf-8"))
            # A merged manifest can be larger than either of its inputs.
            read_json(path)
        for role in _ROLES:
            (stage / role.lower()).mkdir()
        yield stage
        require(not output.exists() and not output.is_symlink(), "INTAKE_OUTPUT_EXISTS")
        stage.rename(output)


def _copy_rows(root, stage, groups):
    for role, rows in groups.items():
        for row in rows:
            relative = Path(role.lower()) / (row["record_id"] + ".csv")
            raw = _read(root / relative, row["source_sha256"])
            with (stage / relative).open("xb") as stream:
                stream.write(raw)


def compose_project(previous, incoming, output):
    """Build a complete candidate from previous TRAIN/CAL and an R93 increment.

    incoming/equipment.json must match the previous card. increment.json uses
    the same dataset header and contains only additional TRAIN, optional
    CALIBRATION and fresh VALIDATION records, with matching CSV directories.
    """
    previous, incoming = Path(previous), Path(incoming)
    cards, old = _base(previous, incoming)
    increment = read_json(incoming / "increment.json")
    merged, added, combined, params, receipt = _merge(cards, old, increment)
    with _stage(Path(output), merged) as stage:
        _copy_rows(previous, stage, old)
        _copy_rows(incoming, stage, added)
        _verify(stage, combined, params)
    return receipt


def write_increment(previous, expanded, output):
    """Export a reusable increment from a complete, append-only project."""
    previous, expanded = Path(previous), Path(expanded)
    cards, old = _base(previous, expanded)
    target = _cards(expanded, ("equipment", "trial", "monitor", "train", "calibration", "audit"))
    source, cal, held = (_records(target[k], cards["train"])
                         for k in ("train", "calibration", "audit"))
    extra = (source[len(old["TRAIN"]):] + cal[len(source) + len(old["CALIBRATION"]):]
             + held[len(source):])
    increment = {**cards["train"], "records": extra}
    merged, added, combined, params, receipt = _merge(cards, old, increment)
    require(_fingerprint(merged) == _fingerprint(target), "INTAKE_NOT_APPEND_ONLY")
    _verify(expanded, combined, params)
    with _stage(Path(output), {"equipment": cards["equipment"], "increment": increment}) as stage:
        _copy_rows(expanded, stage, added)
    return receipt
