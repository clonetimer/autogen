"""Assemble a small offline classifier from a trusted TRAIN selection plan.

The digest protects against accidental edits. The upstream planner owns evidence
verification and input masking. Only the four sequence encoders below have a
defined readout here. Other eligible components remain design candidates.
"""
from __future__ import annotations

import math

import torch
from torch import nn

from .io import digest
from .mechanism_components import default_component_registry
from .mechanism_torch_components import build_component


_SUPPORTED = frozenset({"slow_dynamics_ssm", "transient_tcn", "multiscale_temporal",
                        "shared_group_encoder"})


def _names(items):
    return (isinstance(items, list) and items and all(isinstance(x, str) and x for x in items)
            and len(items) == len(set(items)))


def _select(plan):
    if (not isinstance(plan, dict) or plan.get("schema") != "phm.autogen.mechanism-selection.v1"
            or plan.get("data_role") != "TRAIN" or plan.get("task") != "classification"
            or not isinstance(plan.get("candidates"), list)):
        raise ValueError("INVALID_CLASSIFIER_PLAN")
    if plan.get("plan_sha256") != digest({k: v for k, v in plan.items() if k != "plan_sha256"}):
        raise ValueError("PLAN_DIGEST_MISMATCH")
    inputs = plan.get("input_channels")
    if not _names(inputs) or len(inputs) > 256:
        raise ValueError("INVALID_INPUT_CHANNELS")
    limits = plan.get("resource_limits")
    for key in ("max_parameters", "max_latency_ms"):
        limit = limits.get(key) if isinstance(limits, dict) else None
        if (type(limit) not in (int, float) or limit <= 0
                or (type(limit) is float and not math.isfinite(limit))):
            raise ValueError("INVALID_RESOURCE_BUDGET:" + key)

    registry = default_component_registry()
    selected = {}
    for row in plan["candidates"]:
        if not isinstance(row, dict) or row.get("status") not in ("ELIGIBLE", "REFUSED"):
            raise ValueError("INVALID_PLAN_CANDIDATE")
        name = row.get("component_id")
        if not isinstance(name, str) or not name:
            raise ValueError("INVALID_PLAN_COMPONENT")
        if row["status"] == "REFUSED" or name not in _SUPPORTED:
            continue
        spec = registry.get(name)
        channels, relations = row.get("channels"), row.get("relation_ids")
        samples = row.get("sample_count")
        if (not _names(channels) or not set(channels).issubset(inputs)
                or not spec.min_channels <= len(channels) <= spec.max_channels):
            raise ValueError("INVALID_BRANCH_CHANNELS")
        if (not _names(relations) or type(samples) is not int
                or samples < spec.applicable_conditions["min_samples"]):
            raise ValueError("INVALID_BRANCH_SUPPORT")
        # One path per family. More jointly valid training points take priority.
        rank = (-samples, channels, sorted(relations))
        if name not in selected or rank < selected[name]:
            selected[name] = rank
    if not selected:
        raise ValueError("NO_SUPPORTED_ELIGIBLE_BRANCH")
    return [dict(component_id=name, channels=list(channels), relation_ids=relations,
                 sample_count=-neg_count, indices=[inputs.index(c) for c in channels])
            for name, (neg_count, channels, relations) in sorted(selected.items())]


class _WindowClassifier(nn.Module):
    def __init__(self, plan, branches, classes, hidden_size):
        super().__init__()
        self.channels = len(plan["input_channels"])
        self.indices = {}
        self.encoders = nn.ModuleDict()
        edges = []
        for branch in branches:
            name = branch["component_id"]
            self.indices[name] = tuple(branch["indices"])
            width = len(branch["indices"])
            config = dict(input_channels=width, hidden_size=hidden_size)
            if name == "shared_group_encoder":
                # Only the verified alias group enters this branch.
                config["groups"] = [list(range(width))]
            self.encoders[name] = build_component(name, **config)
            edges.extend([["input", name], [name, "concat"]])
        self.head = nn.Linear(hidden_size * len(branches), classes)
        count = sum(p.numel() for p in self.parameters())
        if count > plan["resource_limits"]["max_parameters"]:
            raise ValueError("NETWORK_PARAMETER_BUDGET_EXCEEDED")
        self.topology = dict(
            schema="phm.autogen.mechanism-classifier.v1", plan_sha256=plan["plan_sha256"],
            input_channels=list(plan["input_channels"]), hidden_size=hidden_size,
            classes=classes, branches=branches, readout="temporal_mean",
            edges=edges + [["concat", "temporal_mean"], ["temporal_mean", "linear_logits"]],
            parameters=count, latency_measured=False, production_approved=False,
        )

    def forward(self, x):
        if (x.ndim != 3 or x.shape[-1] != self.channels or not x.shape[0]
                or not 2 <= x.shape[1] <= 4096 or x.dtype != self.head.weight.dtype):
            raise ValueError("expected [batch,time,channels] with 2..4096 steps and model dtype")
        outputs = []
        for name, module in self.encoders.items():
            values = module(x[..., self.indices[name]])
            if name == "shared_group_encoder":
                values = values.squeeze(2)
            outputs.append(values)
        return self.head(torch.cat(outputs, dim=-1).mean(dim=1))


def build_classifier(plan: dict, *, classes: int, hidden_size: int = 8) -> nn.Module:
    """Build an untrained classifier for fixed, synchronized [B,T,C] windows.

    Supply channels in plan order. Persist the plan and topology with the
    numerical state and rebuild from the same plan before strict state loading.
    """
    if type(classes) is not int or not 2 <= classes <= 4096:
        raise ValueError("INVALID_CLASS_COUNT")
    if type(hidden_size) is not int or not 1 <= hidden_size <= 512:
        raise ValueError("INVALID_HIDDEN_SIZE")
    return _WindowClassifier(plan, _select(plan), classes, hidden_size)
