"""Full-batch CPU fitting and supervised transfer of binary window classifiers."""
from __future__ import annotations

import torch
from torch.nn import functional as F

from ..industrial_contracts.contracts import HASH, _fingerprint
from .networks import build_network, dump_weights, restore_network
from .telemetry import MAX_VALUES, MAX_WINDOWS, require

_SCHEMA = "phm.autogen.neural_fit.v1"
_FIELDS = {
    "schema", "spec", "weights", "center", "scale", "seed", "steps", "learning_rate",
    "class_counts", "trainable_parameters", "freeze_encoder", "parent_weight_sha256",
    "weight_sha256", "encoder_sha256", "artifact_sha256",
}
_SCALE_FLOOR = 1e-6
_MAX_HIDDEN_VALUES = 4_000_000


def _check_options(seed, steps, learning_rate, freeze_encoder, has_parent):
    require(type(seed) is int and 0 <= seed < 2**32, "NEURAL_SEED")
    require(type(steps) is int and 1 <= steps <= 1000, "NEURAL_STEPS")
    require(type(learning_rate) in (int, float) and 0 < learning_rate <= 1,
            "NEURAL_LEARNING_RATE")
    require(type(freeze_encoder) is bool and (not freeze_encoder or has_parent),
            "NEURAL_FREEZE_REQUIRES_PARENT")


def _check_size(count, spec, *, training):
    require(type(count) is int and 1 <= count <= MAX_WINDOWS
            and count * spec["samples"] * spec["channels"] <= MAX_VALUES,
            "NEURAL_DATA_BUDGET")
    if training:
        require(count * spec["samples"] * spec["width"] <= _MAX_HIDDEN_VALUES,
                "NEURAL_HIDDEN_BUDGET")


def _windows(x, spec, *, training=False):
    require(type(x) is list, "NEURAL_WINDOW_BATCH")
    _check_size(len(x), spec, training=training)
    require(all(type(window) is list and len(window) == spec["samples"]
                and all(type(row) is list and len(row) == spec["channels"]
                        and all(type(v) in (float, int) and -1e12 <= v <= 1e12 for v in row)
                        for row in window)
                for window in x), "NEURAL_WINDOW_VALUES")
    # Subtract the baseline before converting to float32 for high-offset sensors.
    return torch.tensor(x, dtype=torch.float64, device="cpu")


def _encoder_hash(weights):
    return _fingerprint({k: v for k, v in weights.items() if k.startswith("encoder.")})


def _restore(artifact):
    require(type(artifact) is dict and set(artifact) == _FIELDS
            and artifact["schema"] == _SCHEMA, "NEURAL_ARTIFACT")
    parent = artifact["parent_weight_sha256"]
    require(parent is None or (type(parent) is str and HASH.fullmatch(parent)),
            "NEURAL_PARENT_DIGEST")
    frozen = artifact["freeze_encoder"]
    _check_options(artifact["seed"], artifact["steps"], artifact["learning_rate"],
                   frozen, parent is not None)
    spec, weights = artifact["spec"], artifact["weights"]
    model = restore_network(spec, weights)
    counts = artifact["class_counts"]
    require(type(counts) is list and len(counts) == 2
            and all(type(n) is int and n > 0 for n in counts), "NEURAL_CLASS_COUNTS")
    _check_size(sum(counts), spec, training=True)
    params = (model.head if frozen else model).parameters()
    require(type(artifact["trainable_parameters"]) is int
            and artifact["trainable_parameters"] == sum(p.numel() for p in params),
            "NEURAL_PARAMETER_COUNT")
    center, scale = artifact["center"], artifact["scale"]
    require(type(center) is list and type(scale) is list
            and len(center) == len(scale) == spec["channels"]
            and all(type(v) is float and -1e12 <= v <= 1e12 for v in center)
            and all(type(v) is float and _SCALE_FLOOR <= v <= 2e12 for v in scale),
            "NEURAL_NORMALIZATION")
    require(artifact["weight_sha256"] == _fingerprint(weights)
            and artifact["encoder_sha256"] == _encoder_hash(weights)
            and artifact["artifact_sha256"] == _fingerprint(
                {k: v for k, v in artifact.items() if k != "artifact_sha256"}),
            "NEURAL_ARTIFACT_DIGEST")
    return (model, torch.tensor(center, dtype=torch.float64, device="cpu"),
            torch.tensor(scale, dtype=torch.float64, device="cpu"))


@torch.inference_mode(False)
@torch.enable_grad()
@torch.autocast("cpu", enabled=False)
def fit_network(spec, x, y, *, seed, steps, learning_rate, initial=None, freeze_encoder=False):
    """Fit on labelled training windows only. Transfer reuses the source scaler."""
    _check_options(seed, steps, learning_rate, freeze_encoder, initial is not None)
    require(type(y) is list and type(x) is list and len(y) == len(x) <= MAX_WINDOWS
            and all(type(label) is int and label in (0, 1) for label in y),
            "NEURAL_BINARY_LABELS")
    counts = [y.count(0), y.count(1)]
    require(min(counts) > 0, "NEURAL_BOTH_CLASSES_REQUIRED")
    if initial is None:
        model = build_network(spec, seed=seed)
        raw = _windows(x, spec, training=True)
        scale, center = torch.std_mean(raw, dim=(0, 1), correction=0)
        scale = scale.clamp_min(_SCALE_FLOOR)
    else:
        model, center, scale = _restore(initial)
        source = initial["spec"]
        require(type(spec) is dict and spec.keys() == source.keys()
                and all(type(v) is type(source[k]) and v == source[k] for k, v in spec.items()),
                "NEURAL_TRANSFER_STRUCTURE")
        raw = _windows(x, spec, training=True)

    inputs = ((raw - center) / scale).float()
    labels = torch.tensor(y, dtype=torch.long, device="cpu")
    # Weighted mean cross-entropy gives each class half of the total loss.
    balance = torch.tensor(counts, dtype=torch.float32, device="cpu").reciprocal()
    model.train()
    if freeze_encoder:
        model.encoder.requires_grad_(False).eval()
        with torch.no_grad():
            inputs = model.encoder(inputs)
        trainable = model.head
    else:
        trainable = model
    params = list(trainable.parameters())
    optimizer = torch.optim.Adam(params, lr=learning_rate)
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(trainable(inputs), labels, weight=balance)
        require(torch.isfinite(loss).item(), "NEURAL_NONFINITE_LOSS")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, max_norm=5.0)
        require(torch.isfinite(norm).item(), "NEURAL_NONFINITE_GRADIENT")
        optimizer.step()

    weights = dump_weights(model)
    artifact = {
        "schema": _SCHEMA, "spec": dict(spec), "weights": weights,
        "center": center.tolist(), "scale": scale.tolist(), "class_counts": counts,
        "seed": seed, "steps": steps, "learning_rate": learning_rate,
        "freeze_encoder": freeze_encoder, "trainable_parameters": sum(p.numel() for p in params),
        "parent_weight_sha256": None if initial is None else initial["weight_sha256"],
        "weight_sha256": _fingerprint(weights), "encoder_sha256": _encoder_hash(weights),
    }
    if freeze_encoder:
        require(artifact["encoder_sha256"] == initial["encoder_sha256"], "NEURAL_ENCODER_CHANGED")
    artifact["artifact_sha256"] = _fingerprint(artifact)
    return artifact


def load_predictor(artifact):
    """Validate and materialize once. Subsequent calls share read-only CPU state."""
    model, center, scale = _restore(artifact)
    spec = dict(artifact["spec"])
    batch = _MAX_HIDDEN_VALUES // (spec["samples"] * max(1, spec["width"]))

    @torch.inference_mode()
    @torch.autocast("cpu", enabled=False)
    def predict(x):
        inputs = ((_windows(x, spec) - center) / scale).float()
        predictions = []
        for chunk in inputs.split(batch):
            predictions.extend(model(chunk).argmax(dim=1).tolist())
        return predictions

    return predict


def predict_network(artifact, x):
    """Predict a batch of windows with the stored training normalization."""
    return load_predictor(artifact)(x)
