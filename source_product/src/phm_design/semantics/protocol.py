"""Bind a field survey and information needs without opening any sample files.

Missing, delayed and unauthorized sources can appear in the inventory. A valid
survey can therefore yield blocking issues. A survey with no blocking issues
still needs a separate point-in-time check of the delivered records.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from fractions import Fraction
from unicodedata import normalize

from ..composition.protocol import (
    _array, _check, _document, _enum, _object, validate_cards, validate_document as validate_v7,
)
from ..industrial.telemetry import RESERVED, STAMP, utc
from ..industrial_contracts.contracts import IDENT
from .capability import CAPABILITIES

_TEMPORAL = {"dispersion", "extrema", "net_change", "local_order", "global_context"}
_METADATA = RESERVED | {"event_observed", "start_utc", "end_utc", "available_utc",
                        "confirmed_utc", "reference_id", "order_id", "time_utc"}


def _id(hint):
    return {"description": hint, "type": "string", "pattern": IDENT.pattern}


def _text(hint, limit=1024):
    return {"description": hint, "type": "string", "pattern": r"\S", "maxLength": limit}


def _quantity(hint, **limits):
    return {"description": hint, "type": "number", **limits}


def _schemas():
    source = _object({
        "id": _id("来源标识。使用同一标识连接通道、标签和原始记录"),
        "kind": _enum("plc", "historian", "waveform", "inspection", "alarm", "work_order",
                      "lab", "registry", "document", "other"),
        "form": _enum("long_csv", "wave_csv", "table_csv", "event_csv", "text", "image", "unknown"),
        "permission": _enum("approved", "denied", "unknown"),
        "availability": _enum("online", "delayed", "offline", "unknown"),
        "description": _text("位置、采集或导出流程、责任方、授权依据及限制"),
    })
    binding = _object({
        "channel": _id("对应 data.json 的通道名"),
        "source": _id("测量来源标识"),
        "field": _text("采集点位或字段原名", 256),
        "unit": _text("原始测量单位，不隐式换算", 64),
        "representation": _enum("raw", "snapshot", "mean", "rms", "count", "state", "unknown"),
        "sampling_hz": _quantity("交付给模型的有效采样率，时序必填", exclusiveMinimum=0),
        "max_delay_s": {
            "description": "从采样到可用的最大保证延迟（秒）。无标签离线探索未确认时填 null",
            "anyOf": [_quantity("延迟上界", minimum=0, maximum=1e9), {"const": None}],
        },
    }, optional=("sampling_hz",))
    label = _object({
        "source": _id("提供真值的独立来源，允许事后确认"),
        "field": _text("目标列名。当前适配器要求 target", 256),
        "verification": _enum("confirmed", "weak", "unknown"),
    })
    observations = _document("observations", "现场可用信息清单", {
        "adapter": _enum("historian", "v7"),
        "as_of_utc": {"description": "本次取数与标签确认的截止时刻，UTC",
                      "type": "string", "pattern": "^" + STAMP.pattern + "$"},
        "sources": _array(source, 1, 512),
        "bindings": _array(binding, 0, 128),
        "label": {"description": "监督任务须填真值来源。无标签离线探索明确填 null",
                  "anyOf": [label, {"const": None}]},
    })
    requirement = _object({
        "id": _id("需求标识"),
        "information": _enum(*CAPABILITIES),
        "channels": _array(_id("承载该信息的通道名"), 1, 128, unique=True),
        "priority": _enum("required", "preferred"),
        "min_samples": {"description": "单个窗口内每通道的最少样本数",
                        "type": "integer", "minimum": 1},
        "min_hz": _quantity("最低有效采样率，无要求填 0", minimum=0),
        "rationale": _text("该信息与判断依据的关系、假设及适用条件"),
    })
    needs = _document("needs", "决策所需信息", {
        "target": _id("与 task.json 的任务目标一致"),
        "decision": _text("在什么时刻对什么对象作出何种判断"),
        "action": _text("该判断支持的后续维保动作或人工复核流程"),
        "decision_delay_s": _quantity("从窗口结束到决策截止的允许延迟（秒）",
                                      minimum=0, maximum=1e9),
        "horizon_s": _quantity("预测提前量（秒）。当前窗口任务填 0", minimum=0),
        "requirements": _array(requirement, 1, 128),
    })
    return {"observations": observations, "needs": needs}


_SCHEMAS = _schemas()


def schemas():
    """A fresh pair of Draft 2020-12 schemas for standalone intake tools."""
    return deepcopy(_SCHEMAS)


def validate_document(kind, doc):
    """Reject malformed declarations. A null label or delay must still be explicit."""
    if type(kind) is not str or kind not in _SCHEMAS:
        raise ValueError("SEMANTIC_DOCUMENT: 未知的现场信息文档")
    try:
        _check(doc, _SCHEMAS[kind], "/" + kind)
    except ValueError as exc:
        # V7's anyOf diagnostics mention component widths. Report the failing
        # non-null branch of these two field declarations instead.
        if kind == "observations" and str(exc).startswith("COMPOSITION_WIDTH:"):
            fields = _SCHEMAS[kind]["properties"]
            if doc.get("label") is not None:
                _check(doc["label"], fields["label"]["anyOf"][0], "/observations/label")
            delay = fields["bindings"]["items"]["properties"]["max_delay_s"]
            for i, binding in enumerate(doc["bindings"]):
                if type(binding) is dict and binding.get("max_delay_s") is not None:
                    _check(binding["max_delay_s"], delay["anyOf"][0],
                           f"/observations/bindings/{i}/max_delay_s")
        raise
    if kind == "observations":
        try:
            utc(doc["as_of_utc"])
        except ValueError as exc:
            raise ValueError("INVALID_UTC: /observations/as_of_utc 请填写有效的 UTC 截止时间") from exc
    key = "sources" if kind == "observations" else "requirements"
    ids = [item["id"].casefold() for item in doc[key]]
    if len(set(ids)) != len(ids):
        raise ValueError(f"DUPLICATE_ID: /{kind}/{key} 标识忽略大小写后须唯一")


def _normalized(name):
    # Conservative alias check only. Never rewrite source identifiers for a join.
    return normalize("NFKC", name).strip().casefold()


def _check_sources(obs, channels, task, sequence, delay, issue):
    exploration = task is None
    historian = obs["adapter"] == "historian"
    form = "long_csv" if historian else ("wave_csv" if sequence else "table_csv")
    if historian and not sequence:
        issue("ADAPTER_LAYOUT", "/observations/adapter", "历史库长表需要时序输入",
              "提供有时间戳的原始时序，或使用 v7 适配器交付表格")
    sources = {s["id"]: s for s in obs["sources"]}

    def source_for(item, path, *, truth=False):
        source = sources.get(item["source"])
        if not source:
            issue("UNKNOWN_SOURCE", path + "/source", f"未登记来源 {item['source']}", "在 sources 中登记来源")
            return None
        if source["permission"] != "approved":
            issue("PERMISSION", path + "/source", f"未确认来源 {source['id']} 的使用权限",
                  "向数据负责人核对授权范围，获准后再使用")
        if exploration and source["availability"] != "online":
            issue("AVAILABILITY", path + "/source", f"来源 {source['id']} 仅用于离线探索",
                  "上线前另行核实测量的实际到达时刻和延迟上界", "WARN")
        elif source["availability"] == "unknown" or (not truth and source["availability"] == "offline"):
            issue("AVAILABILITY", path + "/source", f"来源 {source['id']} 的可用性不满足用途",
                  "核实来源的可用时间。离线结果仅可用作事后确认的标签")
        return source

    label = obs["label"]
    if exploration:
        if label is not None:
            issue("LABEL_NOT_NULL", "/observations/label", "无标签探索不能绑定监督真值",
                  "仅交付无标签波形，明确将 label 填为 null")
    elif label is None:
        issue("LABEL_REQUIRED", "/observations/label", "监督训练缺少独立真值来源",
              "补充已确认的标签及来源，或仅运行无标签离线探索")
    else:
        target = source_for(label, "/observations/label", truth=True)
        if label["verification"] != "confirmed":
            issue("LABEL_VERIFICATION", "/observations/label/verification", "缺少已确认的监督真值",
                  "补充经复核的标签及确认时间，不直接采用告警或推断结果")
        if label["field"] != "target":
            issue("LABEL_FIELD", "/observations/label/field", "适配器要求目标列为 target",
                  "将经确认的目标单独导出为 target")
        if historian and target and (target["kind"], target["form"]) != ("work_order", "event_csv"):
            issue("LABEL_SOURCE", "/observations/label/source", "历史库适配器需要独立的工单事件表",
                  "提供含设备、记录关联键和确认时间的工单事件 CSV")
    counts = Counter(b["channel"] for b in obs["bindings"])
    for name in sorted(channels.keys() - counts.keys()):
        issue("MISSING_BINDING", "/observations/bindings", f"模型通道 {name} 没有现场来源",
              "补齐测点映射，或修订输入通道与需求")
    fields = set()
    blocked = set(_METADATA)
    if label is not None:
        blocked.add(_normalized(label["field"]))
    if task is not None:
        blocked.add(_normalized(task["target"]))
    for i, b in enumerate(obs["bindings"]):
        path = f"/observations/bindings/{i}"
        source = source_for(b, path)
        name = b["channel"]
        key = (b["source"], _normalized(b["field"]))
        if counts[name] > 1:
            issue("DUPLICATE_BINDING", path + "/channel", f"通道 {name} 有多个来源", "每个通道仅映射一次")
        if key in fields:
            issue("DUPLICATE_FIELD", path + "/field", "同一来源测点被重复使用", "删除重复映射或核实原始点位")
        fields.add(key)
        if ((label is not None and b["source"] == label["source"]) or key[1] in blocked
                or (source and source["kind"] in ("work_order", "document"))):
            alias_path = path + ("/field" if key[1] in blocked else "/source")
            issue("LABEL_ALIAS", alias_path, f"通道 {name} 使用了真值来源、受保护字段或事后文档",
                  "移除该输入，仅保留决策时可见的独立测量")
        if source and source["form"] != form:
            issue("SOURCE_FORM", path + "/source", f"通道 {name} 的交付格式应为 {form}",
                  "先按适配器导出数值记录，并保留原始证据与可用时间")
        if b["representation"] == "unknown":
            issue("UNKNOWN_REPRESENTATION", path + "/representation", f"尚不清楚通道 {name} 的生成方式",
                  "确认原始采样、状态或统计口径")
        elif exploration and b["representation"] not in ("raw", "state"):
            issue("RAW_SEQUENCE_REQUIRED", path + "/representation", f"通道 {name} 无法提供原始采样次序",
                  "导出原始波形或按时间连续采样的状态序列")
        if not exploration and b["max_delay_s"] is None:
            issue("DELAY_REQUIRED", path + "/max_delay_s", f"通道 {name} 的可用延迟上界未知",
                  "补充可核实的延迟上界，未知时仅可用于离线探索")
        if name not in channels:
            issue("UNKNOWN_CHANNEL", path + "/channel", f"未声明通道 {name}", "按 data.json 通道名称准确映射")
            continue
        expected = channels[name]
        if b["unit"] != expected["unit"]:
            issue("UNIT_MISMATCH", path + "/unit", f"通道 {name} 的测量与模型单位不符",
                  "核实仪表和换算依据，显式换算后重交")
        slack = 0
        if sequence:
            hz = expected["sampling_hz"]
            if b.get("sampling_hz") != hz:
                issue("RATE_MISMATCH", path + "/sampling_hz", f"通道 {name} 交付采样率与模型不符或未填",
                      "核实有效采样率和同步条件，不用插值冒充原始频率")
            # V7 windows are half-open. The final sample precedes end_utc by one period.
            # Exact rational comparisons avoid a false pass for decimal boundaries.
            slack = 1 / Fraction(str(hz))
        if (not exploration and b["max_delay_s"] is not None
                and Fraction(str(b["max_delay_s"])) > Fraction(str(delay)) + slack):
            issue("LATE_INPUT", path + "/max_delay_s", f"通道 {name} 无法保证在决策前到达",
                  "降低采集延迟、改用更早的窗口，或由业务方重新确认决策时刻")


def _check_needs(needs, spec, bindings, issue):
    sequence = spec["layout"] == "sequence"
    length = spec.get("window_samples", 1)
    for i, request in enumerate(needs["requirements"]):
        severity = "BLOCK" if request["priority"] == "required" else "WARN"
        path = f"/needs/requirements/{i}"
        information = request["information"]
        channels = request["channels"]
        if request["min_samples"] > length:
            issue("MIN_SAMPLES", path + "/min_samples", f"当前输入每通道只有 {length} 个点",
                  "增加有效采样点或调整窗口，并重新核对时限", severity)
        if ((information == "channel_interaction" and len(channels) < 2)
                or (information in _TEMPORAL | {"last_value"} and not sequence)
                or (information == "tabular_value" and sequence)):
            issue("NO_CAPABILITY_INPUT", path + "/information", f"现有通道或布局不支持 {information}",
                  "核对通道数、数据布局及任务需要保留的信息", severity)
        for j, name in enumerate(channels):
            location = f"{path}/channels/{j}"
            binding = bindings.get(name)
            if not binding:
                issue("MISSING_CHANNEL", location, f"需求引用的通道 {name} 未绑定",
                      "核对需求，或补充通道定义和现场映射", severity)
                continue
            hz = binding.get("sampling_hz", 0) if sequence else 0
            if request["min_hz"] > hz:
                issue("MIN_HZ", location, f"通道 {name} 不满足最低采样率 {request['min_hz']} Hz",
                      "交付足够频率的原始观测。表格快照无法证明时间分辨率", severity)
            if information in _TEMPORAL and binding["representation"] not in ("raw", "state"):
                issue("NO_CAPABILITY_INPUT", location, f"{name} 的快照或汇总量不能证明原始时序的 {information}",
                      "保留原始时序或带采样时刻的状态序列，不能从汇总值还原", severity)


def _collector(issues):
    def issue(code, path, detail, action, severity="BLOCK"):
        issues.append(dict(code=code, path=path, detail=detail, action=action, severity=severity))
    return issue


def _check_data(document, issue):
    data, spec = document["data"], document["input"]
    sequence = spec["layout"] == "sequence"
    channels = {c["name"]: c for c in spec["channels"]}
    if data["origin"] == "unknown":
        issue("UNVERIFIED_ORIGIN", "/data/data/origin", "数据来源未确认", "补充测量或模拟来源依据")
    if data["split"] != "physical_group":
        issue("UNSUPPORTED_SPLIT", "/data/data/split", "当前执行仅支持按物理设备隔离",
              "确认可独立留出的设备与记录")
    if sequence:
        rates = {c["sampling_hz"] for c in channels.values()}
        if len(rates) != 1 or min(rates) < 1e-6:
            issue("UNSUPPORTED_CLOCK", "/data/input/channels", "当前时序执行要求同频同步",
                  "核对时钟并先完成有依据的对齐，避免前视和伪造采样点")
    return channels, sequence


def assess_unlabeled(data, obs):
    """Check offline waveform intake with no model, task, label or prediction deadline."""
    validate_v7("data", data)
    validate_document("observations", obs)
    issues = []
    issue = _collector(issues)
    channels, sequence = _check_data(data, issue)
    if not sequence:
        issue("SEQUENCE_REQUIRED", "/data/input/layout", "无标签波形探索需要时序输入",
              "保留原始时间和采样次序，按固定长度的时序交付")
    _check_sources(obs, channels, None, sequence, None, issue)
    return issues


def assess(cards, obs, needs):
    """Return static compatibility issues. Only referenced sources require authorization."""
    validate_cards(cards)
    validate_document("observations", obs)
    validate_document("needs", needs)
    issues = []
    issue = _collector(issues)
    channels, sequence = _check_data(cards["data"], issue)
    task = cards["task"]["task"]
    spec = cards["data"]["input"]
    if task["target"] != needs["target"]:
        issue("TARGET_MISMATCH", "/needs/target", "需求与任务指向不同目标", "核对目标名称、定义及监督来源")
    if task["kind"] not in ("classification", "regression"):
        issue("UNSUPPORTED_TASK", "/task/task/kind", "当前组网仅支持监督分类和回归",
              "保留需求记录，待具备相应算法与评价协议后再执行")
    if needs["horizon_s"] > 0:
        issue("UNSUPPORTED_HORIZON", "/needs/horizon_s", "当前适配器不能证明未来目标与预测时点的对应关系",
              "先明确事件时刻、随访区间及完整性，保持未来任务独立")
    _check_sources(obs, channels, task, sequence, needs["decision_delay_s"], issue)
    _check_needs(needs, spec, {b["channel"]: b for b in obs["bindings"]}, issue)
    return issues
