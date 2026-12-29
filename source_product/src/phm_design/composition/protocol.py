"""Typed, declarative component recipes and independent composition contracts.

The JSON documents contain only data. The exported schemas describe their
syntax. This module also checks references, operation layouts, and constraints
involving more than one document, without importing a training framework.
"""
from __future__ import annotations

from copy import deepcopy
import math
import re

from ..design_input.catalog import build_schema
from ..industrial.telemetry import RESERVED


_DOCUMENTS = ("data", "task", "components", "strategy")
_COMPONENT_ID = r"^[A-Za-z][A-Za-z0-9_-]{0,47}$"
_INDEX = r"n(?:[0-9]|[1-5][0-9]|6[0-3])"
_REFERENCE = rf"^{_INDEX}$"
_PORTS = {
    "encoder": (["sequence"], "sequence"),
    "readout": (["sequence"], "vector"),
    "feature": (["vector"], "vector"),
    "fusion": (["vector", "vector"], "vector"),
    "head": (["vector"], "vector"),
}
_SEQUENCE = {"conv", "res_tcn", "self_attention", "difference"}
_POOL = {"mean", "statistics", "last", "tail_mean"}
_MERGE = {"concat", "add", "gated_add"}


def _version(kind):
    return f"phm.autogen.{kind}.v1"


def default_components():
    """A fresh library. User macros and built-ins share the exact same format."""
    def op(name, *refs, **args):
        return dict(op=name, inputs=list(refs) or ["x0"], args=args)

    def item(name, role, *nodes):
        inputs, output = _PORTS[role]
        return dict(id=name, role=role, inputs=inputs.copy(), output=output, nodes=list(nodes))

    return {"schema": _version("components"), "items": [
        item("mean", "readout", op("mean")),
        item("stats", "readout", op("statistics")),
        item("last", "readout", op("last")),
        item("conv", "encoder", op("conv", width=6, kernel=3, dilation=1), op("silu", "n0")),
        item("tcn", "encoder", op("res_tcn", width=6, kernel=3, dilation=1)),
        item("attention", "encoder", op("self_attention", width=8, heads=2)),
        item("delta", "encoder", op("difference")),
        item("dense", "feature", op("linear", width=8), op("silu", "n0")),
        item("concat", "fusion", op("concat", "x0", "x1")),
        item("gate", "fusion", op("gated_add", "x0", "x1")),
        item("add", "fusion", op("add", "x0", "x1")),
        item("head", "head", op("linear", width="$outputs")),
    ]}


def _object(fields, optional=()):
    return {"type": "object", "properties": fields, "additionalProperties": False,
            "required": [name for name in fields if name not in optional]}


def _document(kind, title, fields, optional=()):
    return {"$schema": "https://json-schema.org/draft/2020-12/schema", "title": title,
            **_object({"schema": {"type": "string", "const": _version(kind)}, **fields}, optional)}


def _int(lo, hi):
    return {"type": "integer", "minimum": lo, "maximum": hi}


def _array(item, lo, hi, *, unique=False):
    return {"type": "array", "minItems": lo, "maxItems": hi, "items": item, "uniqueItems": unique}


def _enum(*options):
    return {"type": "string", "enum": list(options)}


def _when(field, value, **properties):
    return {"if": {"properties": {field: {"const": value}}, "required": [field]},
            "then": {"properties": properties}}


def _component_schema():
    convolution = {"width": _int(1, 128), "kernel": {"type": "integer", "enum": [1, 3, 5, 7, 9]},
                   "dilation": _int(1, 8)}
    arguments = {
        "linear": {"width": {"anyOf": [_int(1, 128), {"const": "$outputs"}]}},
        "conv": convolution, "res_tcn": convolution,
        "self_attention": {"width": _int(2, 128), "heads": _int(1, 16)},
        "tail_mean": {"window": _int(1, 4096)},
    }
    operations = sorted(_SEQUENCE | _POOL | _MERGE | {"linear", "norm", "relu", "silu", "tanh"})
    source = {"type": "string", "pattern": r"^(?:x[01]|n(?:[0-9]|1[01]))$"}
    node = _object({"op": _enum(*operations), "inputs": _array(source, 1, 16, unique=True),
                    "args": {"type": "object"}})
    node["description"] = ("局部算子按列表编号 n0、n1 等。输入引用外部端口 x0、x1 或较早节点。"
                           "算子及参数均来自白名单，禁止引入外部代码。")
    node["allOf"] = []
    for op in operations:
        low = 2 if op in _MERGE else 1
        high = 16 if op == "concat" else low
        node["allOf"].append(_when("op", op, args=_object(arguments.get(op, {})),
                                   inputs={"minItems": low, "maxItems": high}))
    component = _object({
        "id": {"type": "string", "pattern": _COMPONENT_ID},
        "role": _enum(*_PORTS), "inputs": _array(_enum("sequence", "vector"), 1, 2),
        "output": _enum("sequence", "vector"), "nodes": _array(node, 1, 12),
    })
    component["description"] = (
        "一个组件以最后一个局部算子为输出。sequence 端口为 [B,T,C]，vector 为 [B,C]。"
        "输入输出为 float32，不传递掩码或跨窗口隐状态。head 的最后一个算子须为 linear，"
        "宽度设为 $outputs，分类按标签数展开，回归为 1。"
    )
    component["allOf"] = [_when("role", role, inputs={"const": inputs}, output={"const": output})
                          for role, (inputs, output) in _PORTS.items()]
    return _document("components", "组件目录", {"items": _array(component, 1, 32)})


def _strategy_schema():
    extra = ("parent_sha256", "trainable")
    result = _document("strategy", "学习与结构搜索策略", {
        "mode": _enum("initial", "transfer"), "optimizer": _enum("adam", "sgd"),
        "learning_rate": {"type": "number", "exclusiveMinimum": 0, "maximum": 1},
        "steps": _int(1, 500), "max_candidates": _int(1, 32), "max_nodes": _int(1, 64),
        "max_parameters": _int(1, 100_000), "max_macs": _int(1, 10**9),
        "max_memory_mb": _int(1, 10**6),
        "max_fit_seconds": {"type": "number", "exclusiveMinimum": 0, "maximum": 10**7},
        "seed": _int(0, 2**32 - 1), "max_depth": _int(1, 4), "allow_parallel": {"type": "boolean"},
        "parent_sha256": {"type": "string", "pattern": r"^[a-f0-9]{64}$"},
        "trainable": {"description": "解冻输出头、整个网络，或按实例编号指定可训练组件",
                      "anyOf": [_enum("head", "all"),
                                _array({"type": "string", "pattern": _REFERENCE},
                                       1, 64, unique=True)]},
    }, extra)
    for field, description in {
        "max_nodes": "展开所有组件后的算子个数上限",
        "max_depth": "任一路径中 encoder 和 feature 组件数量之和的上限",
        "max_candidates": "拟合候选上限，不包含重复折次及最终重拟合",
        "max_macs": "每样本前向估算乘加次数上限",
        "max_memory_mb": "训练内存估算上限，单位 MiB",
        "max_fit_seconds": "单次拟合结束后核对的时限，单位秒",
        "parent_sha256": "迁移时锁定的父模型摘要，读取其 artifact_sha256",
        "allow_parallel": "是否允许多输入合并，包括组件内部的合并算子",
    }.items():
        result["properties"][field]["description"] = description
    result["allOf"] = [
        _when("mode", "initial", parent_sha256=False, trainable=False),
        {"if": {"properties": {"mode": {"const": "transfer"}}}, "then": {"required": list(extra)}},
    ]
    return result


def _schemas():
    base = build_schema()["properties"]
    data = _document("data", "观测与来源", {k: base[k] for k in ("project_id", "asset", "input", "data")})
    layout = base["input"]["properties"]
    layout["layout"]["description"] = "固定长度时序 [B,T,C] 或数值表格 [B,C]，按 channels 排列"
    layout["window_samples"]["maximum"] = 4096
    for key in ("statistic", "scale_floor"):
        del layout["channels"]["items"]["properties"][key]
    base["task"]["properties"]["labels"]["maxItems"] = 128
    base["task"]["properties"]["healthy_label"]["description"] = "健康类别，异常检测必填"
    task = _document("task", "目标及评价指标", {k: base[k] for k in ("task", "objective")})
    task["allOf"] = []
    for kind, metrics in (("classification", ["worst_recall_specificity", "macro_f1"]),
                          ("regression", ["mae"]), ("forecasting", ["mae"]),
                          ("anomaly_detection", ["health_deviation"]), ("remaining_life", ["concordance"])):
        task["allOf"].append({
            "if": {"properties": {"task": {"properties": {"kind": {"const": kind}}}}},
            "then": {"properties": {"objective": {"properties": {"metric": _enum(*metrics)}}}},
        })
    task["allOf"].append({
        "if": {"properties": {"objective": {"properties": {
            "metric": {"const": "worst_recall_specificity"}}}}},
        "then": {"properties": {"task": {"properties": {"labels": {"maxItems": 2}}}}},
    })
    node = _object({"id": {"type": "string", "pattern": _REFERENCE},
                    "component": {"type": "string", "pattern": _COMPONENT_ID},
                    "inputs": _array({"type": "string", "pattern": rf"^(?:input|{_INDEX})$"},
                                     1, 2, unique=True)})
    node["description"] = "组件实例按拓扑顺序编号 n0、n1 等。输入引用 input 或前序组件的实例编号。"
    network = _document("network", "有向无环组件图", {
        "nodes": _array(node, 1, 64), "output": {"type": "string", "pattern": _REFERENCE},
    })
    return dict(data=data, task=task, components=_component_schema(), strategy=_strategy_schema(),
                network=network)


_SCHEMAS = _schemas()


def schemas():
    """A serializable copy of the four document schemas and the compiled wiring format."""
    return deepcopy(_SCHEMAS)


def _fail(code, path, reason):
    raise ValueError(f"COMPOSITION_{code}: {path} {reason}")


def _child(path, key):
    text = str(key).encode("utf-8", "backslashreplace").decode()
    return path + "/" + text.replace("~", "~0").replace("/", "~1")


def _matches(value, rule):
    """Conditions in the published dialect only use required, properties, enum and const."""
    if "const" in rule:
        return value == rule["const"]
    if "enum" in rule:
        return value in rule["enum"]
    return (all(k in value for k in rule.get("required", ()))
            and all(k not in value or _matches(value[k], v)
                    for k, v in rule.get("properties", {}).items()))


_TYPES = {
    "string": lambda v: type(v) is str,
    "object": lambda v: type(v) is dict,
    "array": lambda v: type(v) is list,
    "boolean": lambda v: type(v) is bool,
    "integer": lambda v: type(v) is int,
    "number": lambda v: type(v) is int or (type(v) is float and math.isfinite(v)),
}


def _check(value, rule, path):
    """Strict JSON types and the finite subset used by our own schema generator."""
    if rule is False:
        _fail("FORBIDDEN", path, "此配置不允许该字段")
    if "type" in rule and not _TYPES[rule["type"]](value):
        _fail("TYPE", path, "需要 " + rule["type"] + " 类型的有效值")
    if "const" in rule and value != rule["const"]:
        _fail("CONST", path, "必须为 " + str(rule["const"]))
    if "enum" in rule and value not in rule["enum"]:
        _fail("CHOICE", path, "可选值 " + "、".join(map(str, rule["enum"])))
    if "anyOf" in rule:
        for option in rule["anyOf"]:
            try:
                _check(value, option, path)
                return
            except ValueError:
                continue
        if path.endswith("/trainable"):
            _fail("TRAINABLE", path, "请选 head、all 或 1 至 64 个不重复的节点编号（n0 至 n63）")
        _fail("WIDTH", path, "宽度需要 1 至 128 的整数，输出头末层使用 $outputs")
    if type(value) is dict:
        props = rule.get("properties", {})
        for field in rule.get("required", ()):
            if field not in value:
                _fail("REQUIRED", _child(path, field), "缺少必填字段")
        for key, item in value.items():
            if type(key) is not str:
                _fail("TYPE", path, "对象键必须是字符串")
            if key in props:
                _check(item, props[key], _child(path, key))
            elif rule.get("additionalProperties") is False:
                _fail("UNKNOWN", _child(path, key), "未知字段")
    elif type(value) is list:
        if len(value) < rule.get("minItems", 0) or len(value) > rule.get("maxItems", len(value)):
            _fail("SIZE", path, "条目数量或输入端口数量不合法")
        if "items" in rule:
            for i, item in enumerate(value):
                _check(item, rule["items"], _child(path, i))
        if rule.get("uniqueItems") and len(set(value)) != len(value):
            _fail("DUPLICATE", path, "列表项必须唯一")
    elif type(value) is str:
        if re.search(r"[\ud800-\udfff]", value):
            _fail("UNICODE", path, "文本必须可以编码为 UTF-8")
        if len(value) > rule.get("maxLength", len(value)):
            _fail("LENGTH", path, "字符串过长")
        pattern = rule.get("pattern")
        if pattern == r"\S" and not value.strip():
            _fail("BLANK", path, "内容不能为空白")
        elif pattern and pattern != r"\S" and not re.fullmatch(pattern, value):
            if "/inputs/" in path:
                _fail("REFERENCE_FORMAT", path, "引用必须为合法端口名或前序节点编号")
            _fail("FORMAT", path, "标识或摘要格式不正确")
    elif type(value) in (int, float):
        if ("minimum" in rule and value < rule["minimum"]
                or "exclusiveMinimum" in rule and value <= rule["exclusiveMinimum"]
                or "maximum" in rule and value > rule["maximum"]):
            _fail("RANGE", path, "数值超出允许范围")
    for branch in rule.get("allOf", ()):
        if _matches(value, branch["if"]):
            _check(value, branch["then"], path)


def _wiring(nodes, ports, path, *, local):
    """Every nonterminal node and input needs a downstream consumer in this DAG."""
    available = set(ports)
    used = set()
    for i, node in enumerate(nodes):
        name = f"n{i}"
        if not local and node["id"] != name:
            _fail("NODE_ID", f"{path}/{i}/id", f"节点按拓扑顺序编号，此处应为 {name}")
        for j, ref in enumerate(node["inputs"]):
            if ref not in available:
                _fail("REFERENCE", f"{path}/{i}/inputs/{j}", "引用不存在、引用后继节点或形成环路")
            used.add(ref)
        available.add(name)
    dead = available - used - {f"n{len(nodes) - 1}"}
    if dead:
        _fail("DEAD_NODE", path, "以下端口或节点未用于输出 " + "、".join(sorted(dead)))


def _components(items):
    seen = set()
    for i, item in enumerate(items):
        path = f"/components/items/{i}"
        if item["id"] in seen:
            _fail("DUPLICATE_ID", path + "/id", "组件标识重复")
        seen.add(item["id"])
        nodes = item["nodes"]
        ports = {f"x{j}": layout for j, layout in enumerate(item["inputs"])}
        _wiring(nodes, ports, path + "/nodes", local=True)
        for index, node in enumerate(nodes):
            here = f"{path}/nodes/{index}"
            op, args = node["op"], node["args"]
            layouts = {ports[ref] for ref in node["inputs"]}
            if len(layouts) != 1 or (op in _SEQUENCE | _POOL and "sequence" not in layouts):
                _fail("LAYOUT", here + "/inputs", "算子与输入布局不匹配")
            if op == "self_attention" and args["width"] % args["heads"]:
                _fail("HEAD_DIVISIBILITY", here + "/args/heads", "注意力宽度必须能被头数整除")
            terminal = item["role"] == "head" and index == len(nodes) - 1
            if terminal != (op == "linear" and args.get("width") == "$outputs"):
                _fail("OUTPUT_WIDTH", here, "仅输出头末层须为宽度 $outputs 的 linear")
            ports[f"n{index}"] = "vector" if op in _POOL else layouts.pop()
        if ports[f"n{len(nodes) - 1}"] != item["output"]:
            _fail("OUTPUT_LAYOUT", path + "/output", "子图推导的输出布局与声明不同")


def _channel_names(spec, target=None):
    seen = set()
    reserved = RESERVED | {"event_observed", "start_utc", "end_utc"}
    if target is not None:
        reserved = reserved | {target.lower()}
    fields = [(f"channels/{i}/name", c["name"]) for i, c in enumerate(spec["channels"])]
    if "time_field" in spec:
        fields.append(("time_field", spec["time_field"]))
    for key, name in fields:
        field = name.lower()
        if field in reserved:
            _fail("PROTECTED", "/data/input/" + key, "输入不得使用目标、身份标识或其他受保护字段")
        if field in seen:
            _fail("DUPLICATE", "/data/input/" + key, "通道与时间字段须唯一，忽略大小写")
        seen.add(field)


def validate_document(kind, doc):
    """Validate one standalone document. Numerical fitting capabilities are separate."""
    if type(kind) is not str or kind not in _SCHEMAS:
        _fail("DOCUMENT", "/", "未知文档类型")
    _check(doc, _SCHEMAS[kind], "/" + kind)
    if kind == "data":
        _channel_names(doc["input"])
    elif kind == "task":
        task = doc["task"]
        if "healthy_label" in task and task["healthy_label"] not in task["labels"]:
            _fail("LABEL", "/task/task/healthy_label", "健康类别必须在类别列表内")
    elif kind == "components":
        _components(doc["items"])
    elif kind == "network":
        _wiring(doc["nodes"], {"input"}, "/network/nodes", local=False)
        if doc["output"] != doc["nodes"][-1]["id"]:
            _fail("OUTPUT", "/network/output", "输出必须是最后一个节点")


def validate_cards(cards):
    """Check document boundaries and relations without opening any sample file."""
    if type(cards) is not dict:
        _fail("TYPE", "/", "需要四份描述文档组成的对象")
    for kind in _DOCUMENTS:
        if kind not in cards:
            _fail("REQUIRED", "/" + kind, "缺少描述文档")
        validate_document(kind, cards[kind])
    for kind in cards:
        if kind not in _DOCUMENTS:
            _fail("UNKNOWN", _child("", kind), "未知的描述文档")
    task, spec = cards["task"]["task"], cards["data"]["input"]
    _channel_names(spec, task["target"])
