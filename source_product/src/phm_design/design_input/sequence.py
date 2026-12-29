"""Lossless binding of the generic request to the existing industrial engine."""
from __future__ import annotations

from pathlib import Path

from ..industrial.telemetry import _read, require, validate_monitor
from ..industrial.waveform import fit_options
from ..industrial_contracts import compile_source_plan, validate_dataset
from ..industrial_contracts.contracts import (
    DATASET_SCHEMA, EQUIPMENT_SCHEMA, TRIAL_SCHEMA, _canonical, _fingerprint,
)

_FAMILIES = ("rotating_machinery", "process_equipment", "spacecraft")
_MODALITIES = ("vibration", "current", "temperature", "pressure", "speed", "telemetry", "command")
_ENCODERS = ("linear", "cnn1d", "tcn", "gru")


def normalize_numbers(value):
    """JS JSON exporters print e.g. 3.0 as 3. Preserve meaning across editors."""
    if isinstance(value, list):
        return [normalize_numbers(v) for v in value]
    if isinstance(value, dict):
        return {k: normalize_numbers(v) for k, v in value.items()}
    if isinstance(value, float) and value.is_integer() and abs(value) < 2**53:
        return int(value)
    return value


def binding(contract):
    """Retain the original vocabulary even when a legacy adapter uses 'other'."""
    return {"schema": contract["schema"], "contract_sha256": _fingerprint(contract),
            "interface_sha256": _fingerprint(normalize_numbers(
                {k: v for k, v in contract.items() if k != "lifecycle"})),
            "lifecycle": contract["lifecycle"], "contract": contract}


def cards(contract, train):
    contract = normalize_numbers(contract)
    asset, inputs, task = contract["asset"], contract["input"], contract["task"]
    budget, data = contract["budget"], contract["data"]
    channels = inputs["channels"]
    family = asset["family"]
    equipment = {
        "schema": EQUIPMENT_SCHEMA, "equipment_id": asset["type_id"],
        "family": family if family in _FAMILIES else "other", "time_field": inputs["time_field"],
        "channels": [{**{k: c[k] for k in ("name", "unit", "sampling_hz", "available_at_decision")},
                      "modality": c["modality"] if c["modality"] in _MODALITIES else "other"}
                     for c in channels],
    }
    config = None
    families = ["isolation_forest"]
    if task["kind"] == "classification":
        search = dict(contract.get("search", {}))
        families = search.pop("encoders", list(_ENCODERS[:budget["max_trials"]]))
        if "max_parameters" in budget:
            search["max_parameters"] = budget["max_parameters"]
        search["filter_infeasible"] = True
        search["max_candidates"] = min(63, budget["max_trials"])
        config = fit_options(None, search)["neural"]
    # The binary scorer is symmetric in the two classes. For an unmonitored
    # task with no notion of health, labels[0] is just output index zero.
    zero = task.get("healthy_label", task["labels"][0])
    trial = {
        "schema": TRIAL_SCHEMA, "equipment_id": asset["type_id"],
        "trial_id": contract["project_id"], "task_type": task["kind"],
        "input_channels": [c["name"] for c in channels],
        "labels": task["labels"], "healthy_label": zero,
        "candidate_families": families, "validation_target": "unseen_physical_device",
        "budget": {k: budget[k] for k in ("max_trials", "max_fit_seconds", "max_memory_mb", "seed")},
    }
    dataset = {
        "schema": DATASET_SCHEMA, "dataset_id": contract["project_id"],
        "equipment_id": asset["type_id"], "origin": data["origin"], "license": data["license"],
        "split_protocol": {"mode": data["split"], "embargo_seconds": data["embargo_seconds"]},
        "records": train,
    }
    compile_source_plan(equipment, dataset, trial)
    if "monitor" not in contract:
        return dict(equipment=equipment, trial=trial, train=dataset), config
    monitor = {
        "schema": "phm.autogen.monitor.v1", **contract["monitor"],
        "window_samples": inputs["window_samples"], "signatures": [],
        "statistics": {c["name"]: c["statistic"] for c in channels},
        "scale_floor": {c["name"]: c["scale_floor"] for c in channels},
    }
    validate_monitor(equipment, trial, monitor)
    return dict(equipment=equipment, trial=trial, monitor=monitor, train=dataset), config


def components(spec):
    """Describe the implemented network, including the fusion and readout dimensions."""
    c, t, w = spec["channels"], spec["samples"], spec["width"]
    family = spec["family"]
    pooled = {"linear": "mean_std", "cnn1d": "mean_max", "tcn": "mean_max",
              "gru": "last_hidden"}[family]
    size = {"linear": 2*c, "cnn1d": 2*w, "tcn": 2*w, "gru": w}[family]
    bands = min(4, t // 2) * c if spec.get("fusion") else 0
    return dict(input_shape=["B", t, c], normalization="train_channel_standardization",
                encoder=family, pooling=pooled, temporal_features=size,
                spectral_features=bands, fusion="concat" if bands else "none",
                head="linear", head_input=size + bands, output_shape=["B", 2])


def stage(source, directory, bundle_cards, *, calibration=None, validation=None,
          auxiliary=None, update=False):
    """Isolate train data. For evaluation, materialize separate hash-checked roles."""
    directory = Path(directory)
    equipment, train = bundle_cards["equipment"], bundle_cards["train"]
    groups = {"train": train["records"]}
    documents = {"equipment": equipment} if update else dict(bundle_cards)
    if validation is not None:
        groups.update(calibration=calibration or [], validation=validation)
        complete = {**train, "records": sum(groups.values(), [])}
        validate_dataset(complete, equipment, bundle_cards["trial"])
        if update:
            documents["increment"] = complete
        else:
            documents["calibration"] = {**train, "records": train["records"] + calibration}
            documents["audit"] = {**train, "records": train["records"] + validation}
    if auxiliary is not None:
        groups["unlabeled"] = auxiliary
        documents["unlabeled"] = dict(schema="phm.autogen.unlabeled.v1",
                                      equipment_id=equipment["equipment_id"], records=auxiliary)
    for name, obj in documents.items():
        (directory / f"{name}.json").write_text(_canonical(obj), encoding="utf-8")
    signals = source / "signals"
    require(not signals.is_symlink(), "INPUT_SIGNAL_PATH")
    for role, records in groups.items():
        (directory / role).mkdir()
        for row in records:
            file = row["record_id"] + ".csv"
            raw = _read(signals / file, row["source_sha256"])
            (directory / role / file).write_bytes(raw)


class SequenceClassifier:
    """An unmonitored binary classifier. Inputs are ordered [batch, time, channels]."""

    def __init__(self, artifact, labels):
        from ..industrial.neural_fit import load_predictor

        self._predict = load_predictor(artifact)
        self.labels = tuple(labels)

    def predict(self, windows):
        return [self.labels[i] for i in self._predict(windows)]
