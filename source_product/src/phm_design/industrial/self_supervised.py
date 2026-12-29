"""Masked waveform pretraining against full-window autocorrelation targets."""
from __future__ import annotations

from copy import deepcopy
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

from ..industrial_contracts.contracts import _fingerprint
from .networks import dump_weights
from .neural_fit import _check_options, _encoder_hash, _restore, _windows
from .neural_search import check_fit_budget
from .telemetry import require


def _autocorrelation(raw, lags):
    """Return [window, channel, lag] targets and a [window, channel] validity mask."""
    # Reference each channel to its first sample before centering to avoid
    # cancellation at high DC offsets and give exact zero for constant channels.
    delta = raw - raw[:, :1]
    centered = delta - delta.mean(dim=1, keepdim=True)
    energy = centered.square().sum(dim=1)
    valid = energy > 0
    require(valid.any(dim=0).all().item(), "SSL_CONSTANT_CHANNEL")
    denominator = energy.masked_fill(~valid, 1.0)
    correlations = [
        (centered[:, lag:] * centered[:, :-lag]).sum(dim=1) / denominator
        for lag in lags
    ]
    return torch.stack(correlations, dim=-1).float(), valid


def _mask(inputs, width, rng):
    """Occlude a common time block across channels, independently per window."""
    count, samples, _ = inputs.shape
    start = torch.randint(samples - width + 1, (count, 1), generator=rng, device="cpu")
    offset = torch.arange(samples, device="cpu") - start
    return inputs.masked_fill(((offset >= 0) & (offset < width)).unsqueeze(-1), 0.0)


def _budget(trial, spec, count, projection_size, outputs):
    budget = trial.get("budget") if type(trial) is dict else None
    require(type(budget) is dict and type(budget.get("max_memory_mb")) is int
            and 1 <= budget["max_memory_mb"] <= 1_000_000
            and type(budget.get("max_fit_seconds")) in (float, int)
            and 0 < budget["max_fit_seconds"] <= 1e7, "SSL_BUDGET")
    base = check_fit_budget(spec, count, trial)
    # Additional FP32 equivalents for autocorrelation, masks, targets and Adam.
    extra = count * (spec["samples"] * (12 * spec["channels"] + 3) + 8 * outputs)
    estimate = base + 4 * (extra + 8 * projection_size)
    require(estimate <= budget["max_memory_mb"] * 1024**2, "SSL_MEMORY_ESTIMATE")
    return estimate


def _intermediate(parent, model):
    """Retain last supervised fit metadata. The SSL receipt describes this stage."""
    weights = dump_weights(model)
    require(all(v == parent["weights"][k] for k, v in weights.items() if k.startswith("head.")),
            "SSL_CLASSIFIER_CHANGED")
    encoder_hash = _encoder_hash(weights)
    require(encoder_hash != parent["encoder_sha256"], "SSL_ENCODER_UNCHANGED")
    artifact = {k: deepcopy(v) for k, v in parent.items() if k not in ("weights", "artifact_sha256")}
    artifact.update(weights=weights, weight_sha256=_fingerprint(weights),
                    encoder_sha256=encoder_hash, parent_weight_sha256=parent["weight_sha256"])
    artifact["artifact_sha256"] = _fingerprint(artifact)
    return artifact


@torch.inference_mode(False)
@torch.enable_grad()
@torch.autocast("cpu", enabled=False)
def pretrain_encoder(parent, x, *, seed, steps, learning_rate, trial):
    """Adapt only an encoder on verified, fold-local unlabelled CPU windows.

    Predict normalized temporal autocorrelations of the intact waveform from
    masked inputs. Discard the temporary linear projection after optimization.
    Pass the resulting intermediate to supervised fit_network(initial=...).
    """
    _check_options(seed, steps, learning_rate, False, True)
    model, center, scale = _restore(parent)
    spec = parent["spec"]
    samples, channels = spec["samples"], spec["channels"]
    require(spec["family"] != "linear", "SSL_LEARNED_ENCODER_REQUIRED")
    require(samples >= 4 and type(x) is list and len(x) >= 2, "SSL_MINIMUM_DATA")
    lags = [lag for lag in (1, 2, 4) if lag <= samples // 2]
    mask_samples = samples // 4
    features, outputs = model.head.in_features, channels * len(lags)
    projection_size = (features + 1) * outputs
    estimate = _budget(trial, spec, len(x), projection_size, outputs)
    start = perf_counter()
    raw = _windows(x, spec, training=True)
    target, valid = _autocorrelation(raw, lags)
    inputs = ((raw - center) / scale).float()
    rng = torch.Generator(device="cpu").manual_seed(seed)
    projection = nn.Linear(features, outputs, device="meta", dtype=torch.float32).to_empty(device="cpu")
    bound = features ** -0.5
    nn.init.uniform_(projection.weight, -bound, bound, generator=rng)
    nn.init.zeros_(projection.bias)
    encoder = model.encoder.train()
    params = [*encoder.parameters(), *projection.parameters()]
    optimizer = torch.optim.Adam(params, lr=learning_rate)

    def objective(masked):
        prediction = projection(encoder(masked)).reshape_as(target)
        loss = F.mse_loss(prediction[valid], target[valid])
        require(torch.isfinite(loss).item(), "SSL_NONFINITE_LOSS")
        return loss

    # The two reported losses use identical occlusions. These are training
    # diagnostics only and never determine a stopping time or winning strategy.
    first = _mask(inputs, mask_samples, rng)
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss = objective(first if step == 0 else _mask(inputs, mask_samples, rng))
        if step == 0:
            initial_loss = loss.item()
        loss.backward()
        norm = nn.utils.clip_grad_norm_(params, max_norm=5.0)
        require(torch.isfinite(norm).item(), "SSL_NONFINITE_GRADIENT")
        optimizer.step()
    with torch.no_grad():
        final_loss = objective(first).item()
    artifact = _intermediate(parent, model)
    receipt = {
        "schema": "phm.autogen.self_supervised.v1", "objective": "MASKED_AUTOCORRELATION",
        "seed": seed, "steps": steps, "learning_rate": learning_rate,
        "windows": len(x), "lags": lags, "mask_samples": mask_samples,
        "valid_window_channels": int(valid.sum().item()),
        "initial_loss": initial_loss, "final_loss": final_loss,
        "encoder_parameters": sum(p.numel() for p in encoder.parameters()),
        "projection_parameters": projection_size,
        "trainable_parameters": sum(p.numel() for p in params),
        "input_sha256": _fingerprint(x), "encoder_sha256": artifact["encoder_sha256"],
        "parent_artifact_sha256": parent["artifact_sha256"],
        "artifact_sha256": artifact["artifact_sha256"],
        "actual_fit_calls": 1, "estimated_tensor_bytes": estimate,
    }
    require(perf_counter() - start <= trial["budget"]["max_fit_seconds"],
            "SSL_POSTHOC_FIT_SECONDS_EXCEEDED")
    return artifact, receipt
