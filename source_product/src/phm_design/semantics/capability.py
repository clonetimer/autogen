"""Conditional structural capabilities of the V7 primitive DAG, without importing torch.

A tag means an operation that computes or uses this information occurs on a
path to the output. It does not imply recoverability after mixing, a nonzero
learned weight, diagnostic value, or new sensor evidence. Channel and time
coverage still have to be checked against the observed data. Conservative
rules can omit valid implicit encodings. Never match a component by name.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

from ..composition.protocol import _array, _enum, _object, schemas, validate_document
from ..io import digest


_DEFINITIONS = {
    "level": "对原始通道作全窗均值读出，或使用表格中的数值水平。",
    "dispersion": "显式计算原始通道的窗内标准差。",
    "extrema": "显式计算原始通道的窗内最小值和最大值。",
    "last_value": "直接取原始通道的末点。",
    "net_change": "直接取原始通道的末减首，或取等比例的全窗一阶差分均值。",
    "local_order": "路径利用相邻采样点的次序。可仅限于窗口末段。",
    "global_context": "用内容相关的权重在整个窗口交互，不能据此推断时序定位能力。",
    "channel_interaction": "跨原始通道混合后有非线性运算，或直接进行通道耦合。",
    "tabular_value": "使用表格特征。未声明特征的形成过程时不能反推时序性质。",
}
CAPABILITIES = tuple(_DEFINITIONS)
_SCHEMA = "phm.autogen.capabilities.v1"
_TRACE = "phm.autogen.capability-trace.v1"

# axis, operation on that axis, information loss or deployment caveat
_RULES = {
    "conv": ("time", "因果卷积沿时间轴共享权重并混合通道。", "左填充会带来边界效应，膨胀采样会跳点。"),
    "res_tcn": ("time", "两层因果卷积、非线性与残差连接。", "残差后仍会经归一化与激活，不能保证原值保真。"),
    "self_attention": ("time", "全窗内容加权聚合并叠加残差。", "无位置编码和因果掩码，训练使用随机失活，推理关闭。"),
    "difference": ("time", "首点置零，其余为相邻点之差。", "恒定偏移消失，差分可能增强噪声。"),
    "mean": ("time", "对所有时刻按通道求均值。", "无法区分输入序列的排列，短脉冲可能被稀释。"),
    "statistics": ("time", "按通道取均值、标准差、最小、最大、末值、末减首、均方根。", "不保留内点的排列。"),
    "last": ("time", "选取末点。", "无法直接访问早期位置，依赖末点已编码的历史。"),
    "tail_mean": ("time", "仅平均末段。", "末段之前的信息需由上游带入，末段内直接次序丢失。"),
    "linear": ("channel", "沿末轴作仿射投影。", "低秩映射会丢失方向，单独的仿射层不产生非线性交互。"),
    "norm": ("channel", "沿末轴做层归一化。", "共同偏移消失，绝对尺度可能减弱。"),
    "relu": ("element", "逐元素截断负值。", "负区间梯度为零。"),
    "silu": ("element", "输入乘以自身的 sigmoid。", "负半轴存在非单调区间。"),
    "tanh": ("element", "逐元素双曲正切。", "绝对值较大时梯度趋近于零。"),
    "concat": ("branch", "沿末轴并列保留各分支。", "后续层仍可能压缩，拼接本身不学习交互。"),
    "add": ("branch", "相同位置的分支数值相加。", "单独的分支一般不可恢复，异号响应可能抵消。"),
    "gated_add": ("branch", "从两分支联合生成门值并加权求和。", "门饱和会抑制一条路径，门值不能证明故障原因。"),
}
# Stable, per-operator risk identifiers pair with human-readable caveats in _RULES.
_RISKS = {
    "conv": "padding_or_skipped_taps", "res_tcn": "normalized_residual",
    "self_attention": "unmasked_without_position", "difference": "offset_lost",
    "mean": "permutation_invariant", "statistics": "interior_permutation_invariant",
    "last": "earlier_positions_discarded", "tail_mean": "prefix_discarded",
    "linear": "projection_rank", "norm": "common_shift_lost", "relu": "negative_clipping",
    "silu": "non_monotone", "tanh": "saturation", "concat": "width_growth",
    "add": "branch_cancellation", "gated_add": "gate_saturation",
}
_TELESCOPING = "全窗差分均值仅为末减首除以采样点数，无法区分内部排列。"


@dataclass(frozen=True)
class _Flow:
    # Explicit statistics apply only to channels with a direct path from the
    # original input. Concatenation can retain one even if other paths transform it.
    raw: bool = False
    raw_delta: bool = False
    # A linear difference or causal filter followed by an average collapses
    # to sums and endpoints. Nonlinear processing BEFORE pooling can prevent it.
    adjacent: bool = False
    nonlinear_pair: bool = False
    mixed: bool = False
    tags: frozenset[str] = frozenset()

    def provides(self):
        return self.tags | ({"local_order"} if self.adjacent else set())


def _step(op, args, sources, steps, multi):
    """Propagate only along this primitive's incoming edges, including inside macros."""
    if op not in _RULES:
        raise ValueError("SEMANTICS_UNKNOWN_OPERATOR")
    tags = set().union(*(s.tags for s in sources))
    raw = any(s.raw for s in sources)
    delta = any(s.raw_delta for s in sources)
    pair = any(s.adjacent for s in sources)
    nonlinear = any(s.nonlinear_pair for s in sources)
    mixed = any(s.mixed for s in sources)
    risks = [_RULES[op][2]]
    if op in {"mean", "statistics", "last", "tail_mean"}:
        full = op in {"mean", "statistics"} or (op == "tail_mean" and args["window"] == steps)
        last = op == "last" or (op == "tail_mean" and args["window"] == 1)
        if full and raw:
            tags.add("level")
        if full and delta:
            tags.add("net_change")
        if last and raw:
            tags.add("last_value")
        if op == "statistics":
            if raw:
                tags.update(("dispersion", "extrema", "last_value", "net_change"))
            if mixed:
                tags.add("channel_interaction")
        if pair and (nonlinear or last or op == "statistics"):
            tags.add("local_order")
        elif pair:
            risks.append(_TELESCOPING if full and delta else
                         "仅做线性邻域变换再求平均，保守地不计入相邻次序能力。")
        return _Flow(tags=frozenset(tags), mixed=mixed), risks

    if op == "self_attention":
        tags.add("global_context")
    if op in {"conv", "res_tcn"}:
        pair |= args["kernel"] > 1 and args["dilation"] == 1
    if op == "difference":
        pair = True
    if op in {"linear", "conv", "res_tcn", "self_attention", "norm", "gated_add"}:
        mixed |= multi
    if op in {"relu", "silu", "tanh", "res_tcn", "self_attention", "norm", "gated_add"}:
        nonlinear |= pair
        if mixed:
            tags.add("channel_interaction")
    return _Flow(raw=raw and op == "concat",
                 raw_delta=(op == "difference" and raw) or (op == "concat" and delta),
                 adjacent=pair, nonlinear_pair=nonlinear, mixed=mixed,
                 tags=frozenset(tags)), risks


def capability_schema():
    """Schema of the derived, independently serializable component catalog."""
    text = {"type": "string", "pattern": r"\S"}
    sha = {"type": "string", "pattern": "^[a-f0-9]{64}$"}
    layout = _enum("sequence", "vector")
    recipe = schemas()["components"]["properties"]["items"]["items"]["properties"]["nodes"]
    card = _object({
        "id": text, "role": _enum("encoder", "readout", "feature", "fusion", "head"),
        "inputs": _array(layout, 1, 2), "output": layout, "component_sha256": sha,
        "axes": _array(_enum("time", "channel", "element", "branch"), 1, 4, unique=True),
        "operations": _array(_enum(*_RULES), 1, 12), "mechanisms": _array(text, 1, 12),
        "recipe": recipe, "risks": _array(text, 1, 24),
        "operator_risks": _array(_enum(*_RISKS.values()), 1, 12),
        "provides": _array(_enum(*CAPABILITIES), 0, len(CAPABILITIES), unique=True),
    })
    return {"$schema": "https://json-schema.org/draft/2020-12/schema",
            **_object({"schema": {"type": "string", "const": _SCHEMA},
                       "components_sha256": sha, "evidence": _enum("STRUCTURAL_ONLY"),
                       "dtype": _enum("float32"), "state": _enum("window_only"),
                       "mask": _enum("none"),
                       "definitions": _object({k: text for k in CAPABILITIES}),
                       "assumptions": _array(text, 1, 8), "items": _array(card, 1, 32)})}


def capabilities(components):
    """Infer conditional cards from V7 recipes alone. Use trace() for a bound graph."""
    validate_document("components", components)
    items = []
    for item in components["items"]:
        env = {f"x{i}": _Flow(raw=layout == "sequence") for i, layout in enumerate(item["inputs"])}
        risks = []
        for j, node in enumerate(item["nodes"]):
            flow, warnings = _step(node["op"], node["args"], [env[r] for r in node["inputs"]],
                                   steps=None, multi=True)
            env[f"n{j}"] = flow
            risks.extend(warnings)
        ops = [n["op"] for n in item["nodes"]]
        items.append(dict(id=item["id"], role=item["role"], inputs=item["inputs"].copy(),
                          output=item["output"], component_sha256=digest(item),
                          axes=sorted({_RULES[o][0] for o in ops}), operations=ops,
                          recipe=deepcopy(item["nodes"]), operator_risks=[_RISKS[o] for o in ops],
                          mechanisms=[_RULES[o][1] for o in ops], risks=list(dict.fromkeys(risks)),
                          provides=sorted(flow.provides())))
    return dict(schema=_SCHEMA, components_sha256=digest(components), evidence="STRUCTURAL_ONLY",
                dtype="float32", state="window_only", mask="none",
                definitions=_DEFINITIONS.copy(), items=items, assumptions=[
                    "独立描述假设序列端口直接接原始观测，向量端口来源未知。末段长度能否覆盖全窗待编译时核对。",
                    "通道交互仅适用于多个原始通道。以编译后逐节点推导的结果作为结构筛选依据。",
                    "输入为完整 float32 数值。无掩码和跨窗口隐状态。",
                    "能力表示存在计算路径。未验证权重、性能和设备信息的真实性。"])


def trace(spec):
    """Trace an analyze() result or V7 plan candidate, never a user-provided capability claim."""
    if not isinstance(spec, dict) or spec.get("schema") != "phm.autogen.compiled-network.v1":
        raise ValueError("SEMANTICS_COMPILED_NETWORK_REQUIRED")
    # The planner annotates already-compiled candidates with the batch memory estimate.
    if spec.get("spec_sha256") != digest({k: v for k, v in spec.items()
                                          if k not in {"spec_sha256", "estimated_train_bytes"}}):
        raise ValueError("SEMANTICS_SPEC_CHANGED")
    shape = spec["input_shape"]
    steps = shape[1] if len(shape) == 3 else None
    source = _Flow(raw=True) if steps else _Flow(tags=frozenset({"level", "tabular_value"}))
    env = {"input": source}
    ports = {"input": source}
    primitives = {p["id"]: p for p in spec["primitive_nodes"]}
    nodes = []
    for node in spec["nodes"]:
        prior = set().union(*(ports[r].provides() for r in node["inputs"]))
        risks, ops = [], []
        for key in node["primitive_ids"]:
            p = primitives[key]
            flow, warnings = _step(p["op"], p["args"], [env[r] for r in p["inputs"]],
                                   steps=steps, multi=shape[-1] > 1)
            env[key] = flow
            risks.extend(warnings)
            ops.append(p["op"])
        ports[node["id"]] = flow
        now = flow.provides()
        nodes.append(dict(id=node["id"], component=node["component"], role=node["role"],
                          inputs=node["inputs"].copy(), shape=node["shape"].copy(),
                          operations=ops, operator_risks=[_RISKS[o] for o in ops],
                          provides=sorted(now), gained=sorted(now - prior),
                          dropped=sorted(prior - now), risks=list(dict.fromkeys(risks))))
    return dict(schema=_TRACE, spec_sha256=spec["spec_sha256"], provides=nodes[-1]["provides"].copy(),
                evidence="STRUCTURAL_ONLY", nodes=nodes)
