"""TRAIN-only comparison of supervised, moment-aligned and masked adaptation."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from time import perf_counter

import torch

from ..industrial_contracts.contracts import _fingerprint
from .domain_alignment import align_channels
from .neural_fit import _restore, _windows, predict_network
from .neural_search import (
    MAX_FITS, check_fit_budget, fold_metrics, prepare_data, summarize_folds, timed_fit,
)
from .neural_transfer import _fit_controls, _partition
from .self_supervised import _budget as _ssl_budget, pretrain_encoder
from .telemetry import MAX_WINDOWS, require
from .unlabeled import _FIELDS


# Exact ties first retain the incumbent, then prefer parameter-free alignment.
STRATEGIES = ("source_only", "aligned", "frozen", "aligned_frozen", "finetune",
              "scratch", "scratch_long", "pooled", "ssl_frozen", "aligned_ssl")
_ALIGNED = {"aligned", "aligned_frozen", "aligned_ssl"}
_PRETRAIN = ("ssl_frozen", "aligned_ssl")
# One scaler is shared by the three aligned strategies within each split.
_FITS = {"alignment": 1, "pretraining": 2, "supervised": 8}


def _bind_auxiliary(unlabeled, rows, target, groups, trial, spec, train_waves):
    """Recheck the window-to-device binding of the independently verified intake."""
    require(isinstance(unlabeled, tuple) and len(unlabeled) == 3, "ADAPTATION_INTAKE")
    aux, values, receipt = unlabeled
    require(type(aux) is list and 0 < len(aux) <= MAX_WINDOWS
            and all(type(row) is dict and set(row) == _FIELDS for row in aux)
            and type(receipt) is dict and type(values) is dict, "ADAPTATION_UNLABELED")
    environment = receipt.get("environment_id")
    require(type(environment) is str and environment
            and all(rows[i].get("environment_id") == environment for i in target)
            and all(row["environment_id"] == environment for row in aux),
            "ADAPTATION_SINGLE_ENVIRONMENT")
    ids = [row["record_id"] for row in aux]
    devices = [row["physical_id"] for row in aux]
    require(all(type(k) is str and k for k in ids + devices)
            and len(set(ids)) == len(aux) and set(ids) == set(values)
            and set(ids).isdisjoint(r["record_id"] for r in rows), "ADAPTATION_AUX_IDS")
    counts = Counter(devices)
    require(set(counts) == set(groups) and min(counts.values()) >= 2
            and receipt.get("devices") == list(groups) and receipt.get("device_counts") == counts
            and receipt.get("windows") == len(aux), "ADAPTATION_AUX_DEVICES")
    manifest = {"schema": "phm.autogen.unlabeled.v1",
                "equipment_id": trial["equipment_id"], "records": aux}
    require(receipt.get("schema") == "phm.autogen.unlabeled-intake.v1"
            and receipt.get("manifest_sha256") == _fingerprint(manifest), "ADAPTATION_MANIFEST")
    x = [values[key] for key in ids]
    _windows(x, spec, training=True)
    waves = {key: _fingerprint(values[key]) for key in ids}
    require(waves == receipt.get("wave_sha256") and len(set(waves.values())) == len(aux)
            and set(waves.values()).isdisjoint(train_waves), "ADAPTATION_WAVEFORMS")
    return x, devices, receipt


def _fit_split(x, y, trial, config, parent, source, target, aux, devices):
    """No held-out window, tagged or untagged, reaches these fit functions."""
    start = perf_counter()
    aligned, alignment = align_channels(parent, aux, devices)
    require(perf_counter() - start <= trial["budget"]["max_fit_seconds"],
            "ADAPTATION_ALIGNMENT_TIMEOUT")
    controls = _fit_controls(x, y, trial, config, parent, source, target)
    controls["aligned"] = aligned
    seed, rate = trial["budget"]["seed"], config["learning_rate"]
    steps = config["transfer_steps"]
    target_x, target_y = [x[i] for i in target], [y[i] for i in target]

    def supervised(initial=None):
        return timed_fit(parent["spec"], target_x, target_y, trial, seed=seed,
                         learning_rate=rate, steps=steps if initial else 2 * steps,
                         initial=initial, freeze_encoder=initial is not None)

    controls["scratch_long"] = supervised()
    controls["aligned_frozen"] = supervised(aligned)
    pretraining = {}
    for strategy in _PRETRAIN:
        initial, pretraining[strategy] = pretrain_encoder(
            aligned if strategy in _ALIGNED else parent, aux, seed=seed, steps=steps,
            learning_rate=min(rate, 0.003), trial=trial)
        controls[strategy] = supervised(initial)
    return controls, alignment, pretraining


def _evaluate(x, y, trial, config, parent, source, target, groups, aux, devices):
    """Remove every session of the held device from both kinds of training."""
    scores = {name: [] for name in STRATEGIES}
    if len(groups) == 1:
        return scores
    for device, held in groups.items():
        excluded = set(held)
        train = [i for i in target if i not in excluded]
        kept = [i for i, d in enumerate(devices) if d != device]
        fit_aux, assets = [aux[i] for i in kept], [devices[i] for i in kept]
        controls, audit, _ = _fit_split(
            x, y, trial, config, parent, source, train, fit_aux, assets)
        truth, test = [y[i] for i in held], [x[i] for i in held]
        for name, artifact in controls.items():
            uses_aux = name in _ALIGNED or name in _PRETRAIN
            scores[name].append({
                **fold_metrics(device, truth, predict_network(artifact, test)),
                "aux_devices": sorted(set(assets)) if uses_aux else [],
                "aux_windows": len(kept) if uses_aux else 0,
                "aux_sha256": audit["input_sha256"] if uses_aux else None,
            })
    return scores


def _candidate(strategy, artifact, folds, pretraining):
    metrics = (summarize_folds(folds) if folds else
               {"worst_endpoint": None, "macro_balanced_accuracy": None})
    supervised = strategy not in ("source_only", "aligned")
    pretrain = pretraining.get(strategy, {})
    supervised_steps = artifact["steps"] if supervised else 0
    pretrain_steps = pretrain.get("steps", 0)
    return {
        "strategy": strategy, "folds": folds, **metrics,
        "artifact_sha256": artifact["artifact_sha256"],
        "weight_sha256": artifact["weight_sha256"], "encoder_sha256": artifact["encoder_sha256"],
        "steps": supervised_steps + pretrain_steps, "supervised_steps": supervised_steps,
        "pretraining_steps": pretrain_steps, "alignment_fits": int(strategy in _ALIGNED),
        "trainable_parameters": artifact["trainable_parameters"] if supervised else 0,
        "pretraining_parameters": pretrain.get("trainable_parameters", 0),
    }


def estimate_pretraining(trial, spec, count, head_input):
    """Shared bound for the auxiliary batch and temporary projection."""
    outputs = spec["channels"] * sum(lag <= spec["samples"] // 2 for lag in (1, 2, 4))
    return _ssl_budget(trial, spec, count, (head_input + 1) * outputs, outputs)


def adapt_network(rows, values, trial, config, *, parent, new_devices, unlabeled):
    """Select before independent validation. One target domain per proposal."""
    x, y, assets = prepare_data(rows, values, trial)
    source, target, groups = _partition(y, assets, new_devices)
    folds = len(groups) if len(groups) > 1 else 0
    calls = {k: v * (folds + 1) for k, v in _FITS.items()}
    require(sum(calls.values()) <= MAX_FITS, "ADAPTATION_FIT_BUDGET")
    require(type(config["transfer_steps"]) is int and 1 <= config["transfer_steps"] <= 500,
            "ADAPTATION_STEP_BUDGET")
    model, _, _ = _restore(parent)
    spec = parent["spec"]
    require(spec["family"] != "linear" and spec["samples"] >= 4, "ADAPTATION_ENCODER_REQUIRED")
    require(spec["channels"] == len(x[0][0]) and spec["samples"] == len(x[0])
            and spec["family"] in trial["candidate_families"]
            and spec["parameters"] <= config["max_parameters"], "ADAPTATION_PARENT_STRUCTURE")
    waves = [_fingerprint(v) for v in x]
    aux, devices, receipt = _bind_auxiliary(
        unlabeled, rows, target, groups, trial, spec, waves)
    # Preflight the largest (final) split before fitting any fold.
    estimate = check_fit_budget(spec, len(x), trial)
    estimate = max(estimate, estimate_pretraining(trial, spec, len(aux), model.head.in_features))

    scores = _evaluate(x, y, trial, config, parent, source, target, groups, aux, devices)
    controls, alignment, pretraining = _fit_split(
        x, y, trial, config, deepcopy(parent), source, target, aux, devices)
    candidates = [_candidate(k, controls[k], scores[k], pretraining) for k in STRATEGIES]
    winner = "aligned"
    if folds:
        winner = max(candidates, key=lambda c: (
            c["worst_endpoint"], c["macro_balanced_accuracy"]))["strategy"]
    selected = controls[winner]
    report = {
        "schema": "phm.autogen.adaptation.v1",
        "selection_method": ("LEAVE_ONE_NEW_DEVICE_OUT" if folds else
                             "PRESET_SINGLE_DEVICE_NO_RANKING"),
        "selection_scope": "TRAIN", "independent_validation_required": True,
        "selection_objective": (["max_worst_endpoint", "max_macro_balanced_accuracy",
                                 "tie_break_order"] if folds else ["preset_aligned"]),
        "selected_spec": dict(spec), "selected_strategy": winner,
        "tie_break_order": list(STRATEGIES), "learned_encoder": True,
        "source_devices": sorted({assets[i] for i in source}), "new_devices": list(groups),
        "source_windows": len(source), "target_windows": len(target),
        "unlabeled": deepcopy(receipt), "alignment": alignment, "pretraining": pretraining,
        "fit_breakdown": calls, "actual_fit_calls": sum(calls.values()),
        "hard_fit_limit": MAX_FITS, "refit_tensor_bytes_estimate": estimate,
        "seed": trial["budget"]["seed"], "learning_rate": config["learning_rate"],
        "candidates": candidates, "parent_artifact_sha256": parent["artifact_sha256"],
        "selected_artifact_sha256": selected["artifact_sha256"],
        "train_sha256": _fingerprint([rows, waves]), "training_threads": torch.get_num_threads(),
        "trial_sha256": _fingerprint(trial), "config_sha256": _fingerprint(config),
    }
    report["selection_sha256"] = _fingerprint(report)
    return selected, report, controls
