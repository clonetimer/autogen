"""Unlabelled, device-balanced channel normalization for a single target domain."""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
from sys import float_info

import torch

from ..industrial_contracts.contracts import IDENT, _fingerprint
from .neural_fit import _SCALE_FLOOR, _restore, _windows
from .telemetry import require


def _moments(samples, groups):
    """Each device has mass 1/D, distributed uniformly over its time points."""
    means, variances = [], []
    for indices in groups.values():
        points = samples[indices].flatten(0, 1)
        # Center before taking moments for sensors with a large DC offset.
        delta = points - points[0]
        local_mean = delta.mean(0)
        means.append(points[0] + local_mean)
        variances.append((delta - local_mean).square().mean(0))
    means, variances = torch.stack(means), torch.stack(variances)
    center = means.mean(0)
    # Include the between-device term, even for unequal window counts.
    scale = (variances + (means - center).square()).mean(0).sqrt()
    return center, scale, variances


@torch.inference_mode()
@torch.autocast("cpu", enabled=False)
def align_channels(parent, x, devices, *, max_gain=4.0):
    """Return a copy with a target scaler and an audit of its affine correction.

    The caller isolates one domain and the eligible unlabelled training devices.
    For channel c this is equivalent to feeding gain[c]*x + offset[c] into
    the original scaler. Only the new center and scale are used in inference.
    Before and after moments use standardized units. Residuals are measured
    against (0, 1) on these same adaptation windows, not independent evidence.
    """
    require(type(max_gain) in (int, float) and 1 <= max_gain <= float_info.max,
            "ALIGNMENT_GAIN_LIMIT")
    max_gain = float(max_gain)
    _, source_center, source_scale = _restore(parent)
    raw = _windows(x, parent["spec"])
    require(type(devices) is list and len(devices) == len(x)
            and all(type(d) is str and IDENT.fullmatch(d) for d in devices),
            "ALIGNMENT_DEVICE_IDS")
    grouped = defaultdict(list)
    for i, device in enumerate(devices):
        grouped[device].append(i)
    groups = dict(sorted(grouped.items()))
    require(all(len(ids) >= 2 for ids in groups.values()), "ALIGNMENT_WINDOWS_PER_DEVICE")

    # A source scale at the training floor does not identify a gain. Reject
    # flat target sensors per device so differing DC offsets cannot hide them.
    require((source_scale > _SCALE_FLOOR).all().item(), "ALIGNMENT_SOURCE_SCALE_FLOOR")
    center, scale, variances = _moments(raw, groups)
    require((variances > _SCALE_FLOOR ** 2).all().item(), "ALIGNMENT_TARGET_SCALE_COLLAPSE")
    gain = source_scale / scale
    require(((gain <= max_gain) & (scale / source_scale <= max_gain)).all().item(),
            "ALIGNMENT_GAIN_OUT_OF_RANGE")
    offset = source_center - gain * center
    after_center, after_scale, _ = _moments((raw - center) / scale, groups)

    artifact = deepcopy(parent)
    artifact["center"], artifact["scale"] = center.tolist(), scale.tolist()
    del artifact["artifact_sha256"]
    artifact["artifact_sha256"] = _fingerprint(artifact)
    _restore(artifact)
    channels = []
    for i in range(parent["spec"]["channels"]):
        channels.append({
            "index": i,
            "source_center": source_center[i].item(), "source_scale": source_scale[i].item(),
            "target_center": center[i].item(), "target_scale": scale[i].item(),
            "gain": gain[i].item(), "offset": offset[i].item(),
            "before": {"mean": ((center[i] - source_center[i]) / source_scale[i]).item(),
                       "std": (scale[i] / source_scale[i]).item()},
            "after": {"mean": after_center[i].item(), "std": after_scale[i].item()},
            "residual": {"mean": after_center[i].item(), "std": after_scale[i].item() - 1},
        })
    receipt = {
        "schema": "phm.autogen.domain_alignment.v1",
        "method": "DEVICE_BALANCED_CHANNEL_MOMENTS", "windows": len(x),
        "device_counts": {device: len(ids) for device, ids in groups.items()},
        "max_gain": max_gain, "channels": channels, "trainable_parameters": 0,
        "input_sha256": _fingerprint([devices, [_fingerprint(window) for window in x]]),
        "parent_artifact_sha256": parent["artifact_sha256"],
        "artifact_sha256": artifact["artifact_sha256"], "weight_sha256": artifact["weight_sha256"],
    }
    receipt["receipt_sha256"] = _fingerprint(receipt)
    return artifact, receipt
