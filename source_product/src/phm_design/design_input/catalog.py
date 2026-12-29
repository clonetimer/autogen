"""Single source of truth for the design input and its offline form validator.

The exported JSON Schema handles the shape and conditional fields. The last
pass checks relations between values (such as a column versus the target).
Neither pass opens data or makes a claim about an available training backend.
"""
from __future__ import annotations

from copy import deepcopy
import math
import operator
import re

from ..industrial.telemetry import MAX_VALUES, RESERVED
from ..industrial_contracts.contracts import HASH, IDENT

SCHEMA = "phm.autogen.design-input.v1"
_PROTECTED = RESERVED | {"event_observed", "start_utc", "end_utc"}
_NAMESPACE = r"^[A-Za-z][A-Za-z0-9_-]*(?:\.[A-Za-z][A-Za-z0-9_-]*)+$"
_SURROGATE = re.compile(r"[\ud800-\udfff]")


def _object(description, fields, required=None):
    return {"description": description, "type": "object", "properties": fields,
            "required": list(fields if required is None else required),
            "additionalProperties": False}


def _id(description):
    return {"description": description, "type": "string", "pattern": IDENT.pattern}


def _text(description):
    return {"description": description, "type": "string", "pattern": r"\S"}


def _choice(description, *values):
    return {"description": description, "type": "string", "enum": list(values)}


def _number(description, **limits):
    return {"description": description, "type": "number", **limits}


def _int(description, low, high=None):
    rule = {"description": description, "type": "integer", "minimum": low}
    if high is not None:
        rule["maximum"] = high
    return rule


def _choices(description, items, limit):
    return {"description": description, "type": "array", "items": items,
            "minItems": 1, "maxItems": limit, "uniqueItems": True}


def _match(**fields):
    return {"type": "object", "required": list(fields), "properties": fields}


def _forbid(*keys):
    return {"properties": dict.fromkeys(keys, False)}


def _when(condition, **fields):
    return {"if": condition, "then": {"properties": fields}}


def _task():
    rule = _object("预测目标、标签定义和可用监督信息", {
        "kind": _choice("任务类型", "classification", "anomaly_detection",
                        "regression", "forecasting", "remaining_life"),
        "target": _id("预测目标的业务标识，禁止作为输入，样本索引统一使用 target 列"),
        "definition": _text("说明如何判定或计算目标，包括参考时间"),
        "label_source": _text("真值来源、确认方式和可获取时间"),
        "labels": {"description": "全部类别标识，异常检测恰好两类，训练只用健康类",
                   "type": "array", "items": _id("类别标识"), "minItems": 2, "uniqueItems": True},
        "healthy_label": _id("健康类别，异常检测和启用监测的时序二分类必填，提供时必须属于 labels"),
        "unit": _text("连续目标单位，如 h 或 °C"),
        "horizon_seconds": _number("从决策时刻到预测目标时刻的秒数", exclusiveMinimum=0),
    }, ("kind", "target", "definition", "label_source"))
    rule["allOf"] = [
        {"if": _match(kind={"enum": ["classification", "anomaly_detection"]}),
         "then": {"required": ["labels"], **_forbid("unit", "horizon_seconds")}},
        {"if": _match(kind={"const": "anomaly_detection"}),
         "then": {"required": ["healthy_label"], "properties": {"labels": {"maxItems": 2}}}},
        {"if": _match(kind={"enum": ["regression", "forecasting", "remaining_life"]}),
         "then": {"required": ["unit"], **_forbid("labels", "healthy_label")}},
        {"if": _match(kind={"const": "forecasting"}), "then": {"required": ["horizon_seconds"]}},
        {"if": _match(kind={"enum": ["regression", "remaining_life"]}),
         "then": _forbid("horizon_seconds")},
    ]
    return rule


def _input():
    channel = _object("一个决策时已可得的测量量", {
        "name": _id("通道名，与 CSV 列名逐字一致，忽略大小写后仍须唯一"),
        "modality": _id("测量模态，自定义稳定标识，如 vibration 或 pressure"),
        "unit": {**_text("通道物理单位，无量纲可写 1"), "maxLength": 64},
        "available_at_decision": {"description": "确认决策时刻已可获得，不允许未来信息",
                                  "type": "boolean", "const": True},
        "sampling_hz": _number("时序采样频率，单位 Hz", exclusiveMinimum=0, maximum=1e6),
        "statistic": _choice("时序监测窗口的统计量", "mean", "median", "rms"),
        "scale_floor": _number("与统计量同单位的最小尺度", minimum=1e-8, maximum=1e12),
        "description": _text("测点位置、方向或预处理说明"),
    }, ("name", "modality", "unit", "available_at_decision"))
    rule = _object("输入的形状、通道及顺序", {
        "layout": _choice("每样本一段时序或一行表格", "sequence", "tabular"),
        "time_field": _id("信号 CSV 中的 UTC 时间戳列名"),
        "window_samples": _int("固定窗口采样点数，每个通道相同", 2, 100_000),
        "channels": {"description": "按输入列顺序列出通道，不包含时间戳、标识和目标",
                     "type": "array", "minItems": 1, "maxItems": 128, "items": channel},
    }, ("layout", "channels"))
    rule["allOf"] = [
        {"if": _match(layout={"const": "sequence"}),
         "then": {"required": ["time_field", "window_samples"],
                  "properties": {"channels": {"items": {"required": ["sampling_hz"]}}}}},
        {"if": _match(layout={"const": "tabular"}),
         "then": {"properties": {"time_field": False, "window_samples": False,
                                 "channels": {"items": _forbid("sampling_hz", "statistic", "scale_floor")}}}},
    ]
    return rule


def _search():
    return _object("仅时序分类可选，省略时由系统生成候选", {
        "encoders": _choices("允许的编码器", _choice("编码器", "linear", "cnn1d", "tcn", "gru"), 4),
        "spectral_fusion": {"type": "boolean", "description": "是否允许融合频域特征"},
        "widths": _choices("候选隐层宽度", _int("隐层宽度", 1, 128), 128),
        "kernels": _choices("候选卷积核长度", {"description": "1 至 31 的奇数", "type": "integer",
                                          "enum": list(range(1, 32, 2))}, 16),
        "steps": _int("每次初始训练的优化步数", 1, 1000),
        "transfer_steps": _int("迁移优化步数，使用无标签数据时最多 500", 1, 1000),
    }, ())


def _lifecycle():
    rule = _object("模型版本与本批数据的用途", {
        "mode": _choice("初次建模或增量更新", "initial", "update"),
        "parent_version": {"type": "string", "pattern": HASH.pattern,
                           "description": "更新基线版本的小写 SHA-256"},
        "trigger": _choice("更新原因，每批只可追加新设备", "new_devices", "approved_drift", "new_labels"),
        "use_unlabeled": {"type": "boolean", "description": "更新时是否使用无标签适配数据"},
    }, ("mode",))
    update_fields = ["parent_version", "trigger", "use_unlabeled"]
    rule["allOf"] = [
        {"if": _match(mode={"const": "update"}), "then": {"required": update_fields}},
        {"if": _match(mode={"const": "initial"}), "then": _forbid(*update_fields)},
    ]
    return rule


def _relations():
    """Cross-section conditions shared by the schema and the offline checker."""
    def task(kind, **extra):
        return _match(kind={"const": kind}, **extra)

    sequence = _match(layout={"const": "sequence"})
    tabular = _match(layout={"const": "tabular"})
    binary = task("classification", labels={"type": "array", "minItems": 2, "maxItems": 2})
    multi = task("classification", labels={"type": "array", "minItems": 3})
    anomaly = task("anomaly_detection")
    for condition, metric in [
        (_match(task=binary, input=sequence), "worst_recall_specificity"),
        (_match(task=multi, input=sequence), "macro_f1"),
        (_match(task=task("classification"), input=tabular), "macro_f1"),
        (_match(task=anomaly), "health_deviation"),
        (_match(task=task("regression")), "mae"),
        (_match(task=task("forecasting")), "mae"),
        (_match(task=task("remaining_life")), "concordance"),
    ]:
        yield _when(condition, objective={"properties": {"metric": {"const": metric}}})

    statistics = ["statistic", "scale_floor"]
    monitored = {"properties": {"channels": {"items": {"required": statistics}}}}
    yield {"if": _match(input=sequence, task=anomaly),
           "then": {"required": ["monitor"], "properties": {"input": monitored}}}
    yield _when(_match(input=sequence, task=binary, monitor={}),
                task={"required": ["healthy_label"]}, input=monitored)
    unmonitored = _match(input=sequence, task=binary)
    unmonitored["properties"]["monitor"] = False
    yield _when(unmonitored, input={"properties": {"channels": {"items": _forbid(*statistics)}}})
    continuous = _match(kind={"enum": ["regression", "forecasting", "remaining_life"]})
    yield _when(_match(input=tabular), monitor=False, search=False)
    yield _when(_match(input=sequence, task=continuous), monitor=False, search=False)
    yield _when(_match(input=sequence, task=multi), monitor=False)
    yield _when(_match(input=sequence, task=anomaly), search=False)
    for condition in (_match(task=_match(kind={"enum": ["anomaly_detection", "forecasting", "remaining_life"]})),
                      _match(input=sequence, task=task("regression"))):
        yield _when(condition, budget=_forbid("max_parameters"))
    yield _when(_match(lifecycle=_match(mode={"const": "update"}, use_unlabeled={"const": True})),
                search={"properties": {"transfer_steps": {"maximum": 500}}})


def _catalog():
    data = _object("数据来源、使用授权和划分方式", {
        "origin": _choice("数据来源类型", "measured", "native_physics_simulation", "synthetic", "unknown"),
        "license": _text("授权依据和使用范围"),
        "split": _choice("按物理设备隔离或按时间前推", "physical_group", "temporal_forward"),
        "embargo_seconds": _number("设备隔离填 0，时间前推至少 1 秒", minimum=0, maximum=1e9),
    })
    data["allOf"] = [
        _when(_match(split={"const": "physical_group"}), embargo_seconds={"const": 0}),
        _when(_match(split={"const": "temporal_forward"}), embargo_seconds={"minimum": 1}),
    ]
    fields = {
        "schema": {"description": "设计输入协议版本", "type": "string", "const": SCHEMA},
        "project_id": _id("项目标识，同时用于数据集及试验标识"),
        "asset": _object("设备领域信息", {
            "type_id": _id("设备类型标识"), "family": _id("设备族，自定义稳定标识"),
            "description": _text("设备功能、运行工况和边界"),
        }, ("type_id", "family")),
        "task": _task(),
        "input": _input(),
        "data": data,
        "objective": _object("模型选择目标", {
            "metric": _choice("与任务和数据布局匹配的主指标", "worst_recall_specificity",
                              "macro_f1", "mae", "health_deviation", "concordance"),
        }),
        "budget": _object("候选数、资源预算和随机种子", {
            "max_trials": _int("候选试验数量上限", 1, 1000),
            "max_fit_seconds": _number("训练时间预算，单位秒", exclusiveMinimum=0, maximum=1e7),
            "max_memory_mb": _int("内存预算，单位 MB", 1, 1_000_000),
            "seed": _int("可复现实验的随机种子", 0, 2**32 - 1),
            "max_parameters": _int("时序分类及表格分类或回归的模型参数量上限", 1, 100_000),
        }, ("max_trials", "max_fit_seconds", "max_memory_mb", "seed")),
        "lifecycle": _lifecycle(),
        "monitor": _object("监测阈值，时序二分类可选，时序异常检测必填", {
            "warning_z": _number("预警阈值，严格介于解除和报警阈值之间", exclusiveMinimum=0, maximum=1e8),
            "alarm_z": _number("报警阈值，严格大于预警阈值", exclusiveMinimum=0, maximum=1e8),
            "clear_z": _number("解除阈值，严格小于预警阈值", minimum=0, maximum=1e8),
            "raise_windows": _int("触发所需连续窗口数", 1, 10_000),
            "clear_windows": _int("解除所需连续窗口数", 1, 10_000),
        }),
        "search": _search(),
        "acceptance": _object("登记及更新时必须提供的验收门槛", {
            "min_devices": _int("最少独立设备数", 1),
            "min_recall": _number("召回率下限", minimum=0, maximum=1),
            "max_false_alarm": _number("误报率上限", minimum=0, maximum=1),
            "max_regression": _number("相对父版本允许的最大退化", minimum=0, maximum=1),
            "alpha": _number("校准尾部概率，大于 0 且不超过 0.2", exclusiveMinimum=0, maximum=0.2),
        }),
        "extensions": {"description": "仅供追溯的命名空间文本，如 vendor.sensor，不参与拟合",
                       "type": "object", "propertyNames": {"pattern": _NAMESPACE},
                       "additionalProperties": _text("扩展说明文本")},
    }
    return {"$schema": "https://json-schema.org/draft/2020-12/schema",
            "title": "工业诊断与健康评估模型设计输入 v1",
            **_object("设备、数据、预测目标与持续学习策略", fields,
                      ("schema", "project_id", "asset", "task", "input", "data",
                       "objective", "budget", "lifecycle")),
            "allOf": list(_relations())}


_SCHEMA = _catalog()


def build_schema():
    """A fresh, serializable Draft 2020-12 schema, safe for caller edits."""
    return deepcopy(_SCHEMA)


def _numeric(value):
    return type(value) is int or (type(value) is float and math.isfinite(value))


_TYPES = {
    "object": ("对象", lambda x: type(x) is dict),
    "array": ("数组", lambda x: type(x) is list),
    "string": ("字符串", lambda x: type(x) is str),
    "integer": ("整数", lambda x: type(x) is int),
    "number": ("有限数值", _numeric),
    "boolean": ("布尔值 true 或 false", lambda x: type(x) is bool),
}


def _issue(path, code, hint):
    return {"path": path, "code": code, "hint": hint}


def _pointer(path, key):
    token = str(key)
    if _SURROGATE.search(token):
        token = token.encode("utf-8", "backslashreplace").decode("utf-8")
    return path + "/" + token.replace("~", "~0").replace("/", "~1")


def _members(value, rule, path):
    properties = rule.get("properties", {})
    for key in rule.get("required", ()):
        if key not in value:
            child = _pointer(path, key)
            field = _SCHEMA
            for part in child[1:].split("/"):
                field = field["items"] if "items" in field else field["properties"][part]
            yield _issue(child, "required", f"请补充 {key}（{field['description']}）")
    for key, item in value.items():
        child = _pointer(path, key)
        if type(key) is not str:
            yield _issue(child, "type", "对象键必须是字符串")
        elif key in properties:
            yield from _check(item, properties[key], child)
        elif rule.get("additionalProperties") is False:
            yield _issue(child, "unknown", "未知字段，请检查拼写或将追溯说明放入 extensions")
        elif "propertyNames" in rule:
            if not re.fullmatch(rule["propertyNames"]["pattern"], key):
                yield _issue(child, "namespace", "扩展名需带命名空间，例如 vendor.sensor")
            yield from _check(item, rule["additionalProperties"], child)


def _items(value, rule, path):
    if len(value) < rule.get("minItems", 0):
        yield _issue(path, "minItems", f"至少提供 {rule['minItems']} 项")
    if "maxItems" in rule and len(value) > rule["maxItems"]:
        yield _issue(path, "maxItems", f"最多允许 {rule['maxItems']} 项")
    if "items" not in rule:
        return
    seen = set()
    for index, item in enumerate(value):
        child = _pointer(path, index)
        yield from _check(item, rule["items"], child)
        if rule.get("uniqueItems") and type(item) in (str, int):
            if item in seen:
                yield _issue(child, "uniqueItems", "重复选项，请保留唯一值")
            seen.add(item)


def _check(value, rule, path):
    """Evaluate only the keywords generated above, with strict JSON types."""
    if rule is False:
        hint = "当前任务、布局或生命周期不适用此字段，请删除"
        if path.endswith(("/statistic", "/scale_floor")):
            hint = "表格输入或未启用 monitor 的时序二分类请移除此监测参数"
        yield _issue(path, "forbidden", hint)
        return
    if "type" in rule:
        name, valid = _TYPES[rule["type"]]
        if not valid(value):
            yield _issue(path, "type", f"请提供{name}")
            return
    if "const" in rule and (value != rule["const"] or isinstance(value, bool) != isinstance(rule["const"], bool)):
        hint = ("决策时不可用的量禁止作为输入，请剔除该通道"
                if rule["const"] is True else f"此处必须为 {rule['const']}")
        yield _issue(path, "const", hint)
    if "enum" in rule and value not in rule["enum"]:
        yield _issue(path, "enum", "请选择 " + "、".join(map(str, rule["enum"])))
    if type(value) is str:
        # json.loads can decode a lone escaped surrogate. A canonical UTF-8
        # contract fingerprint cannot represent it.
        if rule.get("type") == "string" and _SURROGATE.search(value):
            yield _issue(path, "unicode", "请提供可编码为 UTF-8 的有效文本")
            return
        pattern = rule.get("pattern")
        if pattern == r"\S" and not value.strip():
            yield _issue(path, "blank", "请输入非空内容")
        elif pattern and pattern != r"\S" and not re.fullmatch(pattern, value):
            hint = ("请填写 64 位小写十六进制摘要" if pattern == HASH.pattern
                    else "标识须以英文字母开头，限 1 至 96 位英文字母、数字、点、下划线或短横线")
            yield _issue(path, "pattern", hint)
        if "maxLength" in rule and len(value) > rule["maxLength"]:
            yield _issue(path, "maxLength", f"长度不能超过 {rule['maxLength']} 个字符")
    elif _numeric(value):
        for keyword, compare, text in (("minimum", operator.lt, "大于等于"),
                                       ("exclusiveMinimum", operator.le, "大于"),
                                       ("maximum", operator.gt, "小于等于")):
            if keyword in rule and compare(value, rule[keyword]):
                yield _issue(path, keyword, f"数值必须{text} {rule[keyword]}")
    elif type(value) is dict:
        yield from _members(value, rule, path)
    elif type(value) is list:
        yield from _items(value, rule, path)
    for branch in rule.get("allOf", ()):
        if next(_check(value, branch["if"], path), None) is None:
            yield from _check(value, branch["then"], path)


def _relations_between_values(obj):
    def section(key):
        return obj[key] if type(obj.get(key)) is dict else {}

    task, inputs = section("task"), section("input")
    labels = task.get("labels")
    if type(labels) is list and type(task.get("healthy_label")) is str and task["healthy_label"] not in labels:
        yield _issue("/task/healthy_label", "label", "健康类别必须是 labels 中的一项")

    target = task.get("target")
    names = set()
    channels = inputs.get("channels")
    if type(channels) is not list:
        channels = []
    fields = [("/input/time_field", inputs.get("time_field"))]
    fields += [(f"/input/channels/{i}/name", c.get("name"))
               for i, c in enumerate(channels) if type(c) is dict]
    for path, name in fields:
        if type(name) is not str:
            continue
        lower = name.lower()
        if lower in _PROTECTED or (type(target) is str and lower == target.lower()):
            yield _issue(path, "protected", "输入不得使用目标、未来标签、身份标识或保留列")
        if lower in names:
            yield _issue(path, "duplicate", "通道和时间戳列名不能重复，忽略大小写")
        names.add(lower)

    width = inputs.get("window_samples")
    if type(width) is int and width * len(channels) > MAX_VALUES:
        yield _issue("/input/window_samples", "window_size", f"单窗口通道总采样值不能超过 {MAX_VALUES}")
    monitor = section("monitor")
    for low, high in (("clear_z", "warning_z"), ("warning_z", "alarm_z")):
        if all(_numeric(monitor.get(k)) for k in (low, high)) and monitor[low] >= monitor[high]:
            yield _issue("/monitor/" + high, "order", f"{high} 必须严格大于 {low}")
    trials, encoders = section("budget").get("max_trials"), section("search").get("encoders")
    if type(trials) is int and type(encoders) is list and trials < len(encoders):
        yield _issue("/budget/max_trials", "budget", "试验预算须覆盖每个显式选择的编码器")


def validate_contract(obj):
    """Return field-level issues without mutating input, loading files or fitting."""
    issues = list(_check(obj, _SCHEMA, ""))
    if type(obj) is dict:
        issues.extend(_relations_between_values(obj))
    return issues
