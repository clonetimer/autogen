"""Build an offline, fixed-window classifier from a trusted TRAIN selection.

The digest detects accidental edits. The planner verifies evidence, visibility,
unit compatibility and time alignment before any tensors are bound.
"""
from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
import math
import operator

import torch
from torch import nn

from .io import canonical, digest
from .mechanism_components import default_component_registry
from .mechanism_torch_components import build_component


_GRAPH = "equipment_topology_gnn"
_CONTROL = "conditional_state_transition"
_FORMULA = "differentiable_physics"
_RESIDUAL = "physics_residual_learner"
_WIRED = {_GRAPH, _CONTROL, _FORMULA, _RESIDUAL}
_SUPPORTED = _WIRED | {"slow_dynamics_ssm", "transient_tcn", "multiscale_temporal",
                       "shared_group_encoder"}
_COMPARE = {"eq": operator.eq, "gt": operator.gt, "ge": operator.ge,
            "lt": operator.lt, "le": operator.le}


def _names(items):
    return (isinstance(items, list) and items and all(isinstance(x, str) and x for x in items)
            and len(items) == len(set(items)))


def _valid_wiring(name, wiring, channels):
    if not isinstance(wiring, dict):
        return False
    if name == _GRAPH:
        owner = wiring.get("owner")
        return (set(wiring) == {"owner", "nodes"} and wiring["nodes"] == channels
                and isinstance(owner, str) and owner.strip() and owner not in channels)
    if name == _CONTROL:
        cmd, state = wiring.get("commands"), wiring.get("states")
        return (set(wiring) == {"commands", "states"} and _names(cmd) and _names(state)
                and set(cmd).isdisjoint(state) and set(cmd + state) == set(channels))
    if set(wiring) != {"inputs", "output", "operation", "when"}:
        return False
    args, out, guards = wiring["inputs"], wiring["output"], wiring["when"]
    if (not _names(args) or len(args) != 2 or out not in channels or out in args
            or wiring["operation"] not in ("temperature_span", "sum", "difference")
            or not isinstance(guards, list) or len(guards) > 16):
        return False
    used = {*args, out}
    for rule in guards:
        if (not isinstance(rule, dict) or set(rule) != {"channel", "op", "value", "unit"}
                or rule["channel"] not in channels or rule["channel"] == out
                or not isinstance(rule["op"], str) or rule["op"] not in _COMPARE
                or not isinstance(rule["unit"], str) or not rule["unit"].strip()
                or type(rule["value"]) not in (float, int) or not -1e12 <= rule["value"] <= 1e12):
            return False
        used.add(rule["channel"])
    return used == set(channels)


def _rank(branch):
    return (-branch["sample_count"], branch["channels"], branch["relation_ids"],
            canonical(branch.get("wiring")))


def _formula_key(branch):
    return tuple(branch["relation_ids"]), canonical(branch["wiring"])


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
    options = defaultdict(list)
    excluded = []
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
        branch = dict(component_id=name, channels=list(channels), relation_ids=sorted(relations),
                      sample_count=samples, indices=[inputs.index(c) for c in channels])
        if name in _WIRED:
            if "wiring" not in row:
                excluded.append(dict(component_id=name, relation_ids=sorted(relations),
                                     reason="MISSING_WIRING"))
                continue
            if not _valid_wiring(name, row["wiring"], channels):
                raise ValueError("INVALID_BRANCH_WIRING:" + name)
            branch["wiring"] = deepcopy(row["wiring"])
        options[name].append(branch)

    # Prefer a jointly supported prediction/residual pair over independent winners.
    # The exact formula, predicates and relation IDs must agree on both paths.
    selected = {name: min(rows, key=_rank) for name, rows in options.items() if name != _RESIDUAL}
    formulas = {}
    for branch in sorted(options[_FORMULA], key=_rank):
        formulas.setdefault(_formula_key(branch), branch)
    pairs = []
    for residual in options[_RESIDUAL]:
        formula = formulas.get(_formula_key(residual))
        if formula is None:
            excluded.append(dict(component_id=_RESIDUAL, relation_ids=residual["relation_ids"],
                                 reason="MISSING_PHYSICS_DEPENDENCY"))
        else:
            pairs.append((formula, residual))
    if pairs:
        def pair_rank(pair):
            return -min(b["sample_count"] for b in pair), _rank(pair[0]), _rank(pair[1])
        selected[_FORMULA], selected[_RESIDUAL] = min(pairs, key=pair_rank)
    if not selected:
        reasons = sorted({e["reason"] for e in excluded})
        raise ValueError("NO_SUPPORTED_ELIGIBLE_BRANCH:" + ",".join(reasons))
    return [selected[name] for name in sorted(selected)], sorted(excluded, key=canonical)


def _transform(values, width, default):
    if values is None:
        values = [default] * width
    if (not isinstance(values, list) or len(values) != width
            or any(type(v) not in (int, float) or abs(v) > torch.finfo(torch.get_default_dtype()).max
                   for v in values)):
        raise ValueError("INVALID_TRAIN_NORMALIZATION")
    vector = torch.tensor(values, dtype=torch.get_default_dtype())
    if not torch.isfinite(vector).all() or (default == 1 and (vector <= 0).any()):
        raise ValueError("INVALID_TRAIN_NORMALIZATION")
    return vector


class _WindowClassifier(nn.Module):
    def __init__(self, plan, branches, excluded, classes, hidden_size, mean, scale):
        super().__init__()
        inputs = plan["input_channels"]
        self.channels = len(inputs)
        self.register_buffer("mean", _transform(mean, self.channels, 0))
        self.register_buffer("scale", _transform(scale, self.channels, 1))
        self.indices = {}
        self.encoders = nn.ModuleDict()
        edges = []
        for branch in branches:
            name = branch["component_id"]
            self.indices[name] = tuple(branch["indices"])
            width = len(branch["indices"])
            wiring = branch.get("wiring")
            config = dict(input_channels=width, hidden_size=hidden_size)
            if name == "shared_group_encoder":
                config["groups"] = [list(range(width))]
            elif name == _GRAPH:
                # A clique projects shared ownership, not a physical transfer map.
                branch["adjacency"] = "same_owner_without_self_loops"
                self.register_buffer("adjacency", torch.ones(width, width) - torch.eye(width),
                                     persistent=False)
                config = dict(node_features=1, hidden_size=hidden_size)
            elif name == _CONTROL:
                self.states = tuple(inputs.index(c) for c in wiring["states"])
                self.commands = tuple(inputs.index(c) for c in wiring["commands"])
                config = dict(state_size=len(self.states), command_size=len(self.commands),
                              hidden_size=hidden_size)
            elif name == _FORMULA:
                self.operands = tuple(inputs.index(c) for c in wiring["inputs"])
                self.observation = inputs.index(wiring["output"])
                self.rules = [(inputs.index(r["channel"]), _COMPARE[r["op"]], r["value"])
                              for r in wiring["when"]]
                config = dict(operation=wiring["operation"])
            elif name == _RESIDUAL:
                config = dict(channels=1, hidden_size=hidden_size)
                edges.append([_FORMULA, _RESIDUAL])
            branch["output_width"] = 1 if name == _FORMULA else hidden_size
            self.encoders[name] = build_component(name, **config)
            edges.extend([["input", name], [name, "concat"]])
        self.head = nn.Linear(sum(b["output_width"] for b in branches), classes)
        count = sum(p.numel() for p in self.parameters())
        if count > plan["resource_limits"]["max_parameters"]:
            raise ValueError("NETWORK_PARAMETER_BUDGET_EXCEEDED")
        self.topology = dict(
            schema="phm.autogen.mechanism-classifier.v1", plan_sha256=plan["plan_sha256"],
            input_channels=list(inputs), hidden_size=hidden_size, classes=classes,
            branches=branches, excluded=excluded, readout="temporal_mean",
            edges=edges + [["concat", "temporal_mean"], ["temporal_mean", "linear_logits"]],
            parameters=count, latency_measured=False, production_approved=False,
        )

    def _predict_formula(self, raw):
        # Evaluate predicates and operands in their original units. The measured
        # output supplies only the TRAIN transform, never an operand.
        active = torch.ones(raw.shape[:2], dtype=torch.bool, device=raw.device)
        for i, compare, value in self.rules:
            active &= compare(raw[..., i], value)
        prediction = self.encoders[_FORMULA](raw[..., self.operands])
        prediction = (prediction - self.mean[self.observation]) / self.scale[self.observation]
        return torch.where(active, prediction, 0.).unsqueeze(-1), active.unsqueeze(-1)

    def forward(self, x):
        if (x.ndim != 3 or x.shape[-1] != self.channels or not x.shape[0]
                or not 2 <= x.shape[1] <= 4096 or x.dtype != self.head.weight.dtype):
            raise ValueError("expected [batch,time,channels] with 2..4096 steps and model dtype")
        if not torch.isfinite(x).all():
            raise ValueError("NONFINITE_CLASSIFIER_INPUT")
        z = (x - self.mean) / self.scale
        if _FORMULA in self.encoders:
            prediction, active = self._predict_formula(x)
        outputs = []
        for name, module in self.encoders.items():
            if name == _GRAPH:
                nodes = z[..., self.indices[name]]
                b, t, n = nodes.shape
                messages = module(nodes.reshape(b * t, n, 1), self.adjacency)
                values = messages.mean(dim=1).reshape(b, t, -1)
            elif name == _CONTROL:
                values = module(z[..., self.states], z[..., self.commands])
            elif name == _FORMULA:
                values = prediction
            elif name == _RESIDUAL:
                observation = torch.where(active, z[..., self.observation, None], 0.)
                # Mask *after* the encoder too, so its bias cannot encode an inactive residual.
                values = torch.where(active, module(observation, prediction), 0.)
            else:
                values = module(z[..., self.indices[name]])
                if name == "shared_group_encoder":
                    values = values.squeeze(2)
            outputs.append(values)
        return self.head(torch.cat(outputs, dim=-1).mean(dim=1))


def build_classifier(plan: dict, *, classes: int, hidden_size: int = 8,
                     mean: list | None = None, scale: list | None = None) -> nn.Module:
    """Build an untrained classifier for synchronized [B,T,C] windows.

    Feed raw values in plan order. Optional per-channel TRAIN mean and scale
    default to identity and persist in state_dict. Rebuild with the same plan
    and topology dimensions, then load the numerical state strictly.
    """
    if type(classes) is not int or not 2 <= classes <= 4096:
        raise ValueError("INVALID_CLASS_COUNT")
    if type(hidden_size) is not int or not 1 <= hidden_size <= 512:
        raise ValueError("INVALID_HIDDEN_SIZE")
    branches, excluded = _select(plan)
    return _WindowClassifier(plan, branches, excluded, classes, hidden_size, mean, scale)
