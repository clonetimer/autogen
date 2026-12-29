"""Lower validated component instances to typed, bounded CPU tensor operations.

Only the operator names in the protocol can be constructed. The old graph
compiler implements their shape rules and numerical kernels. This layer provides
native vector inputs, scalar outputs and explicit component ownership.
"""
from __future__ import annotations

from copy import deepcopy
from math import prod

import torch
from torch import nn

from .. import graph as dag
from ..io import digest
from . import protocol


def estimate_bytes(spec, count):
    """Estimate full-batch training storage, not process peak memory or a quota.

    Allow six FP32 copies of parameters, 24 bytes per input value for staging
    and scaling, four copies of intermediates for backward and temporaries, and
    space for labels, logits and loss. Excludes allocator and library overhead.
    """
    if type(count) is not int or count < 1:
        raise ValueError("COMPOSITION_BATCH_SIZE")
    return 24 * spec["parameters"] + count * (
        24 * prod(spec["input_shape"][1:])
        + 4 * (spec["output_bytes"] + spec["workspace_bytes"])
        + 16 * spec["output_shape"][-1] + 64
    )


def _shape(tensor):
    return ["B", tensor.steps, tensor.width] if tensor.layout == "sequence" else ["B", tensor.width]


def _workspace(op, args, inputs, out):
    """Per-case extra FP32 storage. Charge attention even with a fused kernel."""
    steps, width = out.steps, out.width
    channels = inputs[0].width
    if op == "self_attention":
        # Q/K/V, projections, dropout, residual, normalization and dense scores.
        return 4 * (10 * steps * width + 4 * args["heads"] * steps**2)
    if op in ("conv", "res_tcn"):
        padded = steps + (args["kernel"] - 1) * args["dilation"]
        size = padded * channels + steps * channels * args["kernel"]
        if op == "res_tcn":
            size += padded * width + steps * width * (args["kernel"] + 6)
        return 4 * size
    if op == "statistics":
        return 4 * (2 * inputs[0].steps * channels + width)
    if op == "gated_add":
        return 4 * 7 * steps * width
    return 4 * sum(t.steps * t.width for t in inputs)


def _lower(instance, component, ports, types, primitives, outputs, strategy):
    """Give each macro invocation a fresh local namespace, even on shared edges."""
    node_id = instance["id"]
    sources = [ports[ref] for ref in instance["inputs"]]
    if [types[ref].layout for ref in sources] != component["inputs"]:
        raise ValueError(f"COMPONENT_INPUT_LAYOUT: {node_id}")
    start = len(primitives)
    if start + len(component["nodes"]) > strategy["max_nodes"]:
        raise ValueError(f"PRIMITIVE_COUNT_BUDGET: {node_id}")
    local = {f"x{i}": ref for i, ref in enumerate(sources)}
    for i, raw in enumerate(component["nodes"]):
        op = raw["op"]
        args = dict(raw["args"])
        if args.get("width") == "$outputs":
            args["width"] = outputs
        refs = [local[ref] for ref in raw["inputs"]]
        inputs = [types[ref] for ref in refs]
        if len(refs) > 1 and not strategy["allow_parallel"]:
            raise ValueError(f"PARALLEL_DISABLED: {node_id}/n{i}")
        try:
            out, params, macs = dag._infer(op, args, inputs)
        except ValueError as exc:
            raise ValueError(f"{exc}: {node_id}/n{i}") from exc
        if op in {"norm", "res_tcn"} and out.width == 1:
            # LayerNorm over one channel has zero variance for every observation.
            raise ValueError(f"DEGENERATE_NORMALIZATION_WIDTH: {node_id}/n{i}")
        if out.width > 4096 or out.width * out.steps > 1_048_576:
            raise ValueError(f"GRAPH_TENSOR_BUDGET: {node_id}/n{i}")
        key = f"n{len(primitives)}"
        local[f"n{i}"] = key
        types[key] = out
        primitives.append(dict(id=key, op=op, inputs=refs, args=args, owner=node_id,
                               shape=_shape(out), parameters=params, macs=macs,
                               workspace_bytes=_workspace(op, args, inputs, out)))

    group = primitives[start:]
    output = group[-1]["id"]
    if types[output].layout != component["output"]:
        raise ValueError(f"COMPONENT_OUTPUT_LAYOUT: {node_id}")
    ports[node_id] = output
    return dict(**instance, role=component["role"], shape=_shape(types[output]),
                primitive_ids=[n["id"] for n in group],
                parameters=sum(n["parameters"] for n in group),
                macs=sum(n["macs"] for n in group))


def analyze(cards, graph, *, validated=False):
    """Compile without allocating model tensors. Only trusted callers may reuse checked cards.

    Network wiring is validated even when the search loop already checked its
    immutable component catalog. The result has no optimizer or seed dependency.
    """
    if not validated:
        protocol.validate_cards(cards)
    protocol.validate_document("network", graph)
    graph = deepcopy(graph)
    strategy = cards["strategy"]
    data, task = cards["data"]["input"], cards["task"]["task"]
    if task["kind"] not in ("classification", "regression"):
        raise ValueError("COMPOSITION_UNSUPPORTED_TASK")
    outputs = len(task["labels"]) if task["kind"] == "classification" else 1
    layout = "sequence" if data["layout"] == "sequence" else "vector"
    source = dag.TensorType(layout, len(data["channels"]), data.get("window_samples", 1))
    catalog = {item["id"]: item for item in cards["components"]["items"]}
    types, ports, depths = {"input": source}, {"input": "input"}, {"input": 0}
    nodes, primitives = [], []
    fusions = 0
    for instance in graph["nodes"]:
        name = instance["id"]
        component = catalog.get(instance["component"])
        if component is None:
            raise ValueError(f"UNKNOWN_COMPONENT: {name}/{instance['component']}")
        role = component["role"]
        if (role == "head") != (name == graph["output"]):
            raise ValueError(f"NETWORK_TERMINAL_HEAD_REQUIRED: {name}")
        fusions += int(role == "fusion")
        if fusions > 1:
            raise ValueError(f"NETWORK_FUSION_LIMIT: {name}")
        depth = max(depths[ref] for ref in instance["inputs"]) + int(role in {"encoder", "feature"})
        if depth > strategy["max_depth"]:
            raise ValueError(f"COMPONENT_DEPTH_BUDGET: {name}")
        depths[name] = depth
        nodes.append(_lower(instance, component, ports, types, primitives, outputs, strategy))

    final = ports[graph["output"]]
    if types[final] != dag.TensorType("vector", outputs, 1):
        raise ValueError("NETWORK_OUTPUT_SHAPE")
    expanded = dict(schema=dag.SCHEMA, output=final, nodes=[
        dict(id=n["id"], op=n["op"], inputs=n["inputs"], args=n["args"], share="")
        for n in primitives])
    spec = dict(schema="phm.autogen.compiled-network.v1", graph=graph, graph_sha256=digest(graph),
                expanded=expanded, nodes=nodes, primitive_nodes=primitives,
                primitive_count=len(primitives), depth=depths[graph["output"]], fusions=fusions,
                input_shape=_shape(source), output_shape=_shape(types[final]), dtype="float32",
                parameters=sum(n["parameters"] for n in primitives),
                macs=sum(n["macs"] for n in primitives),
                output_bytes=4 * sum(prod(n["shape"][1:]) for n in primitives),
                workspace_bytes=sum(n["workspace_bytes"] for n in primitives))
    if spec["parameters"] > strategy["max_parameters"]:
        raise ValueError("COMPOSITION_PARAMETER_BUDGET")
    if spec["macs"] > strategy["max_macs"]:
        raise ValueError("COMPOSITION_MAC_BUDGET")
    if estimate_bytes(spec, 1) > strategy["max_memory_mb"] * 1024**2:
        raise ValueError("COMPOSITION_MEMORY_BUDGET")
    return {**spec, "spec_sha256": digest(spec)}


def _operator(node, width):
    op, args = node["op"], node["args"]
    if op == "linear":
        return nn.Linear(width, args["width"])
    if op in {"conv", "res_tcn", "self_attention"}:
        make = {"conv": dag.CausalConvolution, "res_tcn": dag.ResidualTCN,
                "self_attention": dag.TemporalSelfAttention}[op]
        return make(width, args)
    if op == "norm":
        return nn.LayerNorm(width)
    if op == "gated_add":
        return dag.Gate(width)
    if op in ("relu", "silu", "tanh"):
        return {"relu": nn.ReLU, "silu": nn.SiLU, "tanh": nn.Tanh}[op]()
    if op in ("difference", "mean", "last", "tail_mean", "statistics", "concat", "add"):
        return dag.Stateless(op, args)
    raise ValueError("COMPOSITION_UNREGISTERED_OPERATOR")


class _Network(nn.Module):
    def __init__(self, spec):
        super().__init__()
        self.input_shape = tuple(spec["input_shape"][1:])
        self.outputs = spec["output_shape"][-1]
        self.operators = nn.ModuleDict()
        widths = {"input": self.input_shape[-1]}
        self.execution = []
        head = spec["graph"]["output"]
        names = []
        for node in spec["primitive_nodes"]:
            name, refs = node["id"], tuple(node["inputs"])
            operator = _operator(node, widths[refs[0]])
            self.operators[name] = operator
            self.execution.append((name, refs))
            widths[name] = node["shape"][-1]
            if node["owner"] == head:
                names.extend(f"operators.{name}.{k}" for k, _ in operator.named_parameters())
        self.head_parameter_names = tuple(names)
        self.output = spec["expanded"]["output"]

    def forward(self, x):
        if (not isinstance(x, torch.Tensor) or x.dtype != torch.float32
                or x.device.type != "cpu" or x.layout != torch.strided):
            raise ValueError("COMPOSITION_CPU_FLOAT32_REQUIRED")
        if tuple(x.shape[1:]) != self.input_shape or not x.shape[0]:
            raise ValueError("COMPOSITION_INPUT_SHAPE")
        if not torch.isfinite(x).all():
            raise ValueError("COMPOSITION_NONFINITE_INPUT")
        values = {"input": x}
        for name, refs in self.execution:
            values[name] = self.operators[name](*(values[ref] for ref in refs))
        result = values[self.output]
        if tuple(result.shape) != (x.shape[0], self.outputs) or result.dtype != torch.float32:
            raise ValueError("COMPOSITION_OUTPUT_SHAPE_OR_DTYPE")
        if not torch.isfinite(result).all():
            raise ValueError("COMPOSITION_NONFINITE_OUTPUT")
        return result


def build(cards, graph):
    """Construct only after checking the original documents, not a supplied audit."""
    spec = analyze(cards, graph)
    with torch.device("cpu"):
        model = _Network(spec).float()
    if sum(p.numel() for p in model.parameters()) != spec["parameters"]:
        raise ValueError("COMPOSITION_PARAMETER_COUNT_MISMATCH")
    return model
