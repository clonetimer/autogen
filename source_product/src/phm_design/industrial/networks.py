"""Bounded, CPU-only search space for binary classification of sensor windows."""
from __future__ import annotations

from itertools import product, zip_longest
import math

import torch
from torch import nn
from torch.nn import functional as F

from .telemetry import require


FAMILIES = ("linear", "cnn1d", "tcn", "gru")
MAX_PARAMETERS = 1_000_000
MAX_CANDIDATES = 64
_FIELDS = {"id", "family", "channels", "samples", "width", "kernel", "parameters"}
_FLOAT_MAX = torch.finfo(torch.float32).max
# Meta construction also lets restore check all shapes before allocating weights.
_META = {"device": "meta", "dtype": torch.float32}


def _integer(value, lower, upper):
    return type(value) is int and lower <= value <= upper


def _dimensions(channels, samples):
    require(_integer(channels, 1, 128) and _integer(samples, 2, 4096),
            "NETWORK_DIMENSIONS")


def _bands(samples):
    return min(4, samples // 2)  # Positive rFFT bins, excluding DC.


def _spec(family, channels, samples, width, kernel, *, bandpower=False):
    """Cost includes the binary head and any residual projection."""
    if family == "linear":
        count = 2 * (2 * channels + 1)
    elif family == "gru":
        count = 3 * width * (channels + width + 2) + 2 * (width + 1)
    else:
        count = width * (channels * kernel + 1) + 2 * (2 * width + 1)
        if family == "tcn":
            count += width * (width * kernel + 1)
            if channels != width:
                count += width * (channels + 1)
    spec = {
        "id": f"{family}_c{channels}_t{samples}_w{width}_k{kernel}",
        "family": family, "channels": channels, "samples": samples,
        "width": width, "kernel": kernel, "parameters": count,
    }
    if bandpower:
        spec["id"] += "_bandpower"
        spec["fusion"] = "bandpower"
        spec["parameters"] += 2 * channels * _bands(samples)
    return spec


def structures(channels: int, samples: int, *, families, widths, kernels,
               max_parameters: int, max_candidates: int, spectral_fusion=False) -> list[dict]:
    """Take the smallest feasible variants round-robin in declared family order.

    Zero denotes an unused dimension. Oversized kernels and models are skipped.
    When enabled, try a matched spectral variant before the next temporal size.
    """
    _dimensions(channels, samples)
    require(type(spectral_fusion) is bool, "NETWORK_SPECTRAL_FUSION")
    require(_integer(max_parameters, 1, MAX_PARAMETERS)
            and _integer(max_candidates, 1, MAX_CANDIDATES), "NETWORK_BUDGET")
    require(type(families) in (list, tuple) and 1 <= len(families) <= len(FAMILIES)
            and all(type(f) is str and f in FAMILIES for f in families)
            and len(set(families)) == len(families), "NETWORK_FAMILIES")
    require(type(widths) in (list, tuple) and 1 <= len(widths) <= 128
            and all(_integer(w, 1, 128) for w in widths)
            and len(set(widths)) == len(widths), "NETWORK_WIDTHS")
    require(type(kernels) in (list, tuple) and 1 <= len(kernels) <= 16
            and all(_integer(k, 1, 31) and k % 2 for k in kernels)
            and len(set(kernels)) == len(kernels), "NETWORK_KERNELS")

    groups = []
    for family in families:
        sizes = (0,) if family == "linear" else widths
        spans = (0,) if family in ("linear", "gru") else kernels
        candidates = [_spec(family, channels, samples, w, k)
                      for w, k in product(sizes, spans) if k <= samples]
        feasible = [s for s in candidates if s["parameters"] <= max_parameters]
        ordered = sorted(feasible, key=lambda s: (s["parameters"], s["width"], s["kernel"]))
        group = []
        for spec in ordered:
            group.append(spec)
            if spectral_fusion and family != "linear":
                fused = _spec(family, channels, samples, spec["width"], spec["kernel"],
                              bandpower=True)
                if fused["parameters"] <= max_parameters:
                    group.append(fused)
        groups.append(group)
    return [s for row in zip_longest(*groups) for s in row if s is not None][:max_candidates]


def _validate(spec):
    require(type(spec) is dict and len(spec) <= len(_FIELDS) + 1
            and set(spec) in (_FIELDS, _FIELDS | {"fusion"}),
            "NETWORK_FIELDS")
    family, channels, samples = spec["family"], spec["channels"], spec["samples"]
    width, kernel = spec["width"], spec["kernel"]
    _dimensions(channels, samples)
    require(type(family) is str and family in FAMILIES and type(spec["id"]) is str
            and _integer(spec["parameters"], 1, MAX_PARAMETERS), "NETWORK_SPEC")
    require(_integer(width, 0, 0) if family == "linear" else _integer(width, 1, 128),
            "NETWORK_WIDTH")
    if family in ("linear", "gru"):
        require(_integer(kernel, 0, 0), "NETWORK_KERNEL")
    else:
        require(_integer(kernel, 1, min(31, samples)) and kernel % 2, "NETWORK_KERNEL")
    fused = "fusion" in spec
    if fused:
        require(family != "linear" and type(spec["fusion"]) is str
                and spec["fusion"] == "bandpower", "NETWORK_FUSION")
    require(spec == _spec(family, channels, samples, width, kernel, bandpower=fused),
            "NETWORK_SPEC")


class _Statistics(nn.Module):
    def forward(self, x):
        return torch.cat((x.mean(dim=1), x.std(dim=1, correction=0)), dim=1)


class _TemporalConv(nn.Module):
    """Centered local filters or a causal, dilated residual block."""

    def __init__(self, channels, width, kernel, residual):
        super().__init__()
        self.left = kernel - 1 if residual else 0
        self.conv = nn.Conv1d(channels, width, kernel, padding=0 if residual else kernel // 2,
                              **_META)
        self.dilated = None
        if residual:
            self.dilated = nn.Conv1d(width, width, kernel, dilation=2, **_META)
            self.skip = (nn.Identity() if channels == width
                         else nn.Conv1d(channels, width, 1, **_META))

    def forward(self, x):
        signal = x.transpose(1, 2)
        y = F.gelu(self.conv(F.pad(signal, (self.left, 0)) if self.left else signal))
        if self.dilated is not None:
            y = F.gelu(self.skip(signal) + self.dilated(F.pad(y, (2 * self.left, 0))))
        # Keep both persistent changes and transient peaks.
        return torch.cat((y.mean(dim=2), y.amax(dim=2)), dim=1)


class _Recurrent(nn.Module):
    def __init__(self, channels, width):
        super().__init__()
        self.gru = nn.GRU(channels, width, batch_first=True, **_META)

    def forward(self, x):
        _, hidden = self.gru(x)
        return hidden[-1]


class _BandFusion(nn.Module):
    """Append per-channel relative energy in contiguous positive-frequency bands."""

    def __init__(self, temporal):
        super().__init__()
        self.temporal = temporal

    def forward(self, x):
        # Double precision protects the power calculation on high-offset sensors.
        # The temporal branch sees the original input, including level and scale.
        samples = x.shape[1]
        signal = x.double()
        spectrum = torch.fft.rfft(signal - signal.mean(1, keepdim=True), dim=1)[:, 1:]
        power = spectrum.abs().square()
        if samples % 2 == 0:
            # Nyquist has no negative-frequency partner. The common factor of
            # two on the other bins cancels in the final normalization.
            power[:, -1] *= 0.5
        bands = torch.tensor_split(power, _bands(samples), dim=1)
        energy = torch.stack([band.sum(1) for band in bands], dim=2)
        total = energy.sum(2, keepdim=True)
        fractions = energy / torch.where(total > 0, total, torch.ones_like(total))
        return torch.cat((self.temporal(x), fractions.flatten(1).float()), dim=1)


class _Classifier(nn.Module):
    def __init__(self, spec):
        super().__init__()
        _validate(spec)
        self.samples, self.channels = spec["samples"], spec["channels"]
        family, width = spec["family"], spec["width"]
        if family == "linear":
            self.encoder, features = _Statistics(), 2 * self.channels
        elif family == "gru":
            self.encoder, features = _Recurrent(self.channels, width), width
        else:
            self.encoder = _TemporalConv(self.channels, width, spec["kernel"], family == "tcn")
            features = 2 * width
        if spec.get("fusion") == "bandpower":
            self.encoder = _BandFusion(self.encoder)
            features += self.channels * _bands(self.samples)
        self.head = nn.Linear(features, 2, **_META)
        require(sum(p.numel() for p in self.parameters()) == spec["parameters"],
                "NETWORK_PARAMETER_COUNT")
        self._weight_shapes = {k: p.shape for k, p in self.state_dict().items()}

    def forward(self, x):
        require(isinstance(x, torch.Tensor) and x.dtype == torch.float32
                and x.device.type == "cpu" and x.layout == torch.strided
                and x.ndim == 3 and x.shape[0] > 0
                and x.shape[1:] == (self.samples, self.channels)
                and torch.isfinite(x).all(), "NETWORK_INPUT")
        logits = self.head(self.encoder(x))
        require(torch.isfinite(logits).all(), "NETWORK_LOGITS")
        return logits


def build_network(spec: dict, seed: int) -> nn.Module:
    """Initialize fan-in scaled weights with an isolated CPU random stream."""
    require(_integer(seed, 0, 2**32 - 1), "NETWORK_SEED")
    model = _Classifier(spec).to_empty(device="cpu")
    generator = torch.Generator(device="cpu").manual_seed(seed)
    for p in model.parameters():
        if p.ndim == 1:
            nn.init.zeros_(p)
        else:
            bound = 1 / math.sqrt(math.prod(p.shape[1:]))
            nn.init.uniform_(p, -bound, bound, generator=generator)
    return model


def dump_weights(model: nn.Module) -> dict:
    """Plain JSON arrays, with no Python object serialization or device tags."""
    require(isinstance(model, _Classifier), "NETWORK_MODEL")
    state = model.state_dict()
    require({k: p.shape for k, p in state.items()} == model._weight_shapes,
            "NETWORK_WEIGHT_SHAPE")
    require(all(p.device.type == "cpu" and p.dtype == torch.float32
                and torch.isfinite(p).all() for p in state.values()), "NETWORK_WEIGHTS")
    return {key: value.tolist() for key, value in state.items()}


def _check_array(values, shape):
    # Recursion depth and total element count are bounded by the trusted model.
    require(type(values) is list and len(values) == shape[0], "NETWORK_WEIGHT_SHAPE")
    if len(shape) == 1:
        require(all(type(v) in (int, float) and -_FLOAT_MAX <= v <= _FLOAT_MAX
                    for v in values), "NETWORK_WEIGHT_VALUE")
    else:
        for row in values:
            _check_array(row, shape[1:])


def restore_network(spec: dict, weights: dict) -> nn.Module:
    """Restore only the exact numeric state of a validated built-in architecture."""
    model = _Classifier(spec)
    state = model.state_dict()
    require(type(weights) is dict and len(weights) == len(state)
            and weights.keys() == state.keys(), "NETWORK_WEIGHT_FIELDS")
    for key, param in state.items():
        _check_array(weights[key], param.shape)
    tensors = {k: torch.tensor(v, dtype=torch.float32, device="cpu") for k, v in weights.items()}
    model.load_state_dict(tensors, strict=True, assign=True)
    return model.eval()
