"""Adapt a registered waveform model using only newly enrolled TRAIN devices."""
from __future__ import annotations

from copy import deepcopy

import torch

from ..industrial_contracts.contracts import _fingerprint
from .neural_fit import load_predictor, predict_network
from .neural_search import (
    MAX_FITS, check_fit_budget, fold_metrics, prepare_data, summarize_folds, timed_fit,
)
from .telemetry import require


# An exact tie prefers updating the head, then retaining the original weights.
_ORDER = ("frozen", "source_only", "finetune", "scratch", "pooled")
_FITS_PER_SPLIT = len(_ORDER) - 1  # The parent is used as-is.


def _partition(y, devices, new_devices):
    require(type(new_devices) is list and new_devices
            and all(type(d) is str for d in new_devices)
            and len(set(new_devices)) == len(new_devices), "TRANSFER_NEW_DEVICES")
    targets = set(new_devices)
    require(targets < set(devices), "TRANSFER_SOURCE_AND_NEW_DEVICES_REQUIRED")
    folds = len(targets) if len(targets) > 1 else 0
    require(_FITS_PER_SPLIT * (folds + 1) <= MAX_FITS, "TRANSFER_FIT_BUDGET")
    groups = {d: [] for d in sorted(targets)}
    source, target = [], []
    for i, device in enumerate(devices):
        if device in groups:
            groups[device].append(i)
            target.append(i)
        else:
            source.append(i)
    require({y[i] for i in source} == {0, 1}, "TRANSFER_SOURCE_BOTH_CLASSES_REQUIRED")
    for indices in groups.values():
        require({y[i] for i in indices} == {0, 1}, "TRANSFER_DEVICE_BOTH_CLASSES_REQUIRED")
    return source, target, groups


def _fit_controls(x, y, trial, config, parent, source, target):
    """The target subset excludes every window from the held-out device."""
    def train(strategy):
        using_parent = strategy in ("frozen", "finetune")
        pool = strategy == "pooled"
        indices = source + target if pool else target
        return timed_fit(
            parent["spec"], [x[i] for i in indices], [y[i] for i in indices], trial,
            seed=trial["budget"]["seed"], learning_rate=config["learning_rate"],
            steps=config["steps" if pool else "transfer_steps"],
            initial=parent if using_parent else None, freeze_encoder=strategy == "frozen",
        )

    return {key: parent if key == "source_only" else train(key) for key in _ORDER}


def _rank(x, y, trial, config, parent, source, target, groups):
    scores = {name: [] for name in _ORDER}
    if len(groups) > 1:
        for device, held in groups.items():
            excluded = set(held)
            train = [i for i in target if i not in excluded]
            controls = _fit_controls(x, y, trial, config, parent, source, train)
            truth = [y[i] for i in held]
            for name, artifact in controls.items():
                predicted = predict_network(artifact, [x[i] for i in held])
                scores[name].append(fold_metrics(device, truth, predicted))

    candidates = []
    for name, folds in scores.items():
        metrics = (summarize_folds(folds) if folds else
                   {"worst_endpoint": None, "macro_balanced_accuracy": None})
        candidates.append({"strategy": name, "folds": folds, **metrics})
    if len(groups) == 1:
        # No train-side cross-device comparison is possible. Never rank on audit data.
        return "frozen", candidates
    winner = max(candidates, key=lambda c: (c["worst_endpoint"], c["macro_balanced_accuracy"]))
    return winner["strategy"], candidates


def transfer_network(rows, values, trial, config, *, parent, new_devices):
    """Return the TRAIN-only winner, study receipt and five independent audit controls.

    The registry establishes parent provenance and immutable equipment, labels and
    channel order. Here every strategy has the same architecture. Pooled refits
    use the original search's step budget, targeting all source + new rows.
    """
    x, y, devices = prepare_data(rows, values, trial)
    source, target, groups = _partition(y, devices, new_devices)
    load_predictor(parent)  # Validate all tensors, normalization and hashes before fitting.
    spec = parent["spec"]
    require(spec["channels"] == len(x[0][0]) and spec["samples"] == len(x[0]),
            "TRANSFER_WINDOW_MISMATCH")
    require(spec["family"] in trial["candidate_families"]
            and spec["parameters"] <= config["max_parameters"], "TRANSFER_PARENT_STRUCTURE")
    estimate = check_fit_budget(spec, len(x), trial)
    strategy, candidates = _rank(x, y, trial, config, parent, source, target, groups)
    controls = _fit_controls(x, y, trial, config, deepcopy(parent), source, target)
    for candidate in candidates:
        key = candidate["strategy"]
        artifact = controls[key]
        candidate.update({
            "artifact_sha256": artifact["artifact_sha256"],
            "weight_sha256": artifact["weight_sha256"],
            "encoder_sha256": artifact["encoder_sha256"],
            "steps": 0 if key == "source_only" else artifact["steps"],
            "trainable_parameters": 0 if key == "source_only" else artifact["trainable_parameters"],
        })
    selected = controls[strategy]
    report = {
        "schema": "phm.autogen.neural_transfer.v1",
        "selection_method": ("LEAVE_ONE_NEW_DEVICE_OUT" if len(groups) > 1 else
                             "PRESET_SINGLE_DEVICE_NO_RANKING"),
        "selection_scope": "TRAIN", "independent_validation_required": True,
        "selection_objective": (["max_worst_endpoint", "max_macro_balanced_accuracy",
                                 "tie_break_order"] if len(groups) > 1 else ["preset_frozen"]),
        "selected_spec": dict(spec), "selected_strategy": strategy,
        "tie_break_order": list(_ORDER), "learned_encoder": spec["family"] != "linear",
        "source_devices": sorted({devices[i] for i in source}), "new_devices": list(groups),
        "source_windows": len(source), "target_windows": len(target),
        "actual_fit_calls": _FITS_PER_SPLIT * (1 + len(candidates[0]["folds"])),
        "hard_fit_limit": MAX_FITS, "refit_tensor_bytes_estimate": estimate,
        "seed": trial["budget"]["seed"], "learning_rate": config["learning_rate"],
        "candidates": candidates,
        "parent_artifact_sha256": parent["artifact_sha256"],
        "selected_artifact_sha256": selected["artifact_sha256"],
        "train_sha256": _fingerprint([rows, [_fingerprint(v) for v in x]]),
        "training_threads": torch.get_num_threads(),
        "trial_sha256": _fingerprint(trial), "config_sha256": _fingerprint(config),
    }
    report["selection_sha256"] = _fingerprint(report)
    return selected, report, controls
