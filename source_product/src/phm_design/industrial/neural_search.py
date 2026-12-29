"""Leave-one-device-out search over predeclared binary waveform classifiers."""
from __future__ import annotations

from collections import defaultdict
from fractions import Fraction
from time import perf_counter

import torch

from ..industrial_contracts.contracts import ContractRejected, _fingerprint
from ..industrial_contracts.design_engine import MAX_SOURCE_FITS as MAX_FITS
from .networks import structures
from .neural_fit import _check_size, fit_network, predict_network
from .telemetry import MAX_VALUES, MAX_WINDOWS, require


def prepare_data(rows, values, trial):
    """Bind verified TRAIN windows by ID. Metadata never enters the signal tensor."""
    labels, healthy = trial["labels"], trial["healthy_label"]
    require(trial["task_type"] == "classification" and len(labels) == 2
            and len(set(labels)) == 2 and healthy in labels, "NEURAL_BINARY_CLASSIFICATION")
    require(trial["validation_target"] == "unseen_physical_device",
            "NEURAL_PHYSICAL_GROUP_REQUIRED")
    require(type(rows) is list and 0 < len(rows) <= MAX_WINDOWS and
            all(type(r) is dict and r.get("role") == "TRAIN" for r in rows), "NEURAL_TRAIN_ONLY")
    ids, devices = [r.get("record_id") for r in rows], [r.get("physical_id") for r in rows]
    require(all(type(k) is str and k for k in ids + devices) and len(set(ids)) == len(rows)
            and type(values) is dict and set(ids) == set(values), "NEURAL_RECORD_BINDING")
    hashes = [r["source_sha256"] for r in rows if "source_sha256" in r]
    require(all(type(d) is str for d in hashes)
            and (not hashes or len(set(hashes)) == len(rows)), "NEURAL_DUPLICATE_SOURCE")
    require(all(r.get("label") in labels for r in rows), "NEURAL_LABEL")
    x = [values[rid] for rid in ids]
    channels = len(trial["input_channels"])
    require(type(x[0]) is list and 2 <= len(x[0]) <= 4096 and 1 <= channels <= 128
            and len(x) * len(x[0]) * channels <= MAX_VALUES, "NEURAL_DATA_BUDGET")
    require(all(type(w) is list and len(w) == len(x[0])
                and all(type(t) is list and len(t) == channels
                        and all(type(v) in (float, int) and -1e12 <= v <= 1e12 for v in t)
                        for t in w) for w in x), "NEURAL_WINDOW_VALUES")
    return x, [int(r["label"] != healthy) for r in rows], devices


def fold_metrics(device, truth, predictions):
    """Count one held-out device. The positive class always denotes a fault."""
    require(len(truth) == len(predictions)
            and all(type(k) is int and k in (0, 1) for seq in (truth, predictions) for k in seq)
            and set(truth) == {0, 1}, "NEURAL_BINARY_FOLD")
    tp = sum(p for y, p in zip(truth, predictions, strict=True) if y)
    fp = sum(p for y, p in zip(truth, predictions, strict=True) if not y)
    fn, tn = truth.count(1) - tp, truth.count(0) - fp
    recall, specificity = tp / (tp + fn), tn / (tn + fp)
    return {
        "physical_id": device, "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "recall": recall, "specificity": specificity,
        "balanced_accuracy": (recall + specificity) / 2,
    }


def summarize_folds(folds):
    """Reward the weakest device/endpoint before the mean, with equal device weights."""
    require(folds and len({f["physical_id"] for f in folds}) == len(folds), "NEURAL_FOLD_IDS")
    # Add exact rates before rounding. Equal totals distributed differently
    # across devices must still reach the declared tie-breaker.
    rates = [(Fraction(f["tp"], f["tp"] + f["fn"]), Fraction(f["tn"], f["tn"] + f["fp"]))
             for f in folds]
    return {
        "worst_endpoint": float(min(min(pair) for pair in rates)),
        "macro_balanced_accuracy": float(sum(a + b for a, b in rates) / (2 * len(folds))),
    }


def check_fit_budget(spec, count, trial):
    """Preflight a full batch, including its refit. This is not an RSS limit."""
    _check_size(count, spec, training=True)
    channels, width = spec["channels"], spec["width"]
    # Estimate FP32 equivalents for inputs/normalization (including FP64),
    # gates/activations, convolution workspaces and model/optimizer states.
    per_sample = 8 * channels + 32 * width + spec["kernel"] * (channels + width)
    if spec.get("fusion") == "bandpower":
        # FP64 centering, complex spectrum, powers, reductions and FFT workspace.
        per_sample += 16 * channels
    estimated = 4 * (count * (spec["samples"] * per_sample + 16) + 8 * spec["parameters"])
    require(estimated <= trial["budget"]["max_memory_mb"] * 1024**2, "NEURAL_MEMORY_ESTIMATE")
    return estimated


def timed_fit(spec, x, y, trial, **kwargs):
    """Reject an overrun after each call. Wall time is excluded from reproducible hashes."""
    check_fit_budget(spec, len(x), trial)
    start = perf_counter()
    artifact = fit_network(spec, x, y, **kwargs)
    require(perf_counter() - start <= trial["budget"]["max_fit_seconds"],
            "NEURAL_POSTHOC_FIT_SECONDS_EXCEEDED")
    return artifact


def _rank(candidate):
    return (-candidate["worst_endpoint"], -candidate["macro_balanced_accuracy"],
            candidate["spec"]["parameters"], candidate["spec"]["id"])


def plan_network(rows, values, trial, config):
    """Use exactly the same feasible structures in preflight and in fitting."""
    x, y, device_ids = prepare_data(rows, values, trial)
    classes = defaultdict(set)
    for device, label in zip(device_ids, y, strict=True):
        classes[device].add(label)
    devices = sorted(classes)
    require(len(devices) >= 2, "NEURAL_INSUFFICIENT_DEVICES")
    require(all(v == {0, 1} for v in classes.values()), "NEURAL_BOTH_CLASSES_PER_DEVICE")
    budget = trial["budget"]
    limit = min(config["max_candidates"], budget["max_trials"], (MAX_FITS - 1) // len(devices))
    require(limit > 0, "NEURAL_NO_REFIT_BUDGET")
    specs = structures(
        len(trial["input_channels"]), len(x[0]), families=trial["candidate_families"],
        widths=config["widths"], kernels=config["kernels"],
        max_parameters=config["max_parameters"], max_candidates=limit,
        spectral_fusion=config.get("spectral_fusion", False),
    )
    require(specs, "NEURAL_NO_FEASIBLE_STRUCTURE")
    estimates, excluded = {}, []
    for spec in specs:
        try:
            estimates[spec["id"]] = check_fit_budget(spec, len(x), trial)
        except ContractRejected as exc:
            # A legacy fixed study still fails as a unit. The input compiler
            # requests a feasible subset before computing any fold scores.
            if not config.get("filter_infeasible") or str(exc) not in {
                    "PHM_NEURAL_MEMORY_ESTIMATE", "PHM_NEURAL_HIDDEN_BUDGET"}:
                raise
            excluded.append({"spec": spec, "reason": str(exc)})
    specs = [s for s in specs if s["id"] in estimates]
    require(specs, "NEURAL_NO_FEASIBLE_STRUCTURE")
    return dict(specs=specs, estimates=estimates, excluded=excluded, devices=devices, limit=limit,
                data=(x, y, device_ids))


def search_network(rows, values, trial, config):
    """Select from TRAIN only and refit the winner once on all TRAIN devices."""
    plan = plan_network(rows, values, trial, config)
    x, y, device_ids = plan["data"]
    specs, estimates = plan["specs"], plan["estimates"]
    devices, limit = plan["devices"], plan["limit"]
    budget = trial["budget"]
    options = dict(seed=budget["seed"], steps=config["steps"], learning_rate=config["learning_rate"])
    candidates = []
    for spec in specs:
        folds = []
        for device in devices:
            train = [i for i, d in enumerate(device_ids) if d != device]
            held = [i for i, d in enumerate(device_ids) if d == device]
            # Fresh initialization and scaler per fold. No held device
            # windows or normalization statistics reach fit_network.
            model = timed_fit(spec, [x[i] for i in train], [y[i] for i in train], trial, **options)
            predictions = predict_network(model, [x[i] for i in held])
            folds.append(fold_metrics(device, [y[i] for i in held], predictions))
        candidates.append({
            "spec": spec, "folds": folds, **summarize_folds(folds),
            "refit_tensor_bytes_estimate": estimates[spec["id"]],
        })

    selected = min(candidates, key=_rank)["spec"]
    artifact = timed_fit(selected, x, y, trial, **options)
    report = {
        "schema": "phm.autogen.neural_search.v1",
        "selection_method": "TRAIN_LEAVE_ONE_DEVICE_OUT",
        "selection_scope": "TRAIN", "independent_validation_required": True,
        "selection_objective": ["max_worst_endpoint", "max_macro_balanced_accuracy",
                                "min_parameters", "ascending_spec_id"],
        "untried_families": [f for f in trial["candidate_families"]
                             if not any(s["family"] == f for s in specs)],
        "devices": devices, "candidates": candidates, "selected_spec": dict(selected),
        "actual_fit_calls": len(devices) * len(specs) + 1, "hard_fit_limit": MAX_FITS,
        "max_candidates": limit, **options,
        "selected_artifact_sha256": artifact["artifact_sha256"],
        "train_sha256": _fingerprint([rows, [_fingerprint(v) for v in x]]),
        "training_threads": torch.get_num_threads(),
        "trial_sha256": _fingerprint(trial), "config_sha256": _fingerprint(config),
    }
    report["selection_sha256"] = _fingerprint(report)
    return artifact, report
