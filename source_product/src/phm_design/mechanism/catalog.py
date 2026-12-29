"""Convert a public-research-catalog.v1 entry and explicit Brick projection.

No file reads or URL resolution. The catalog is a review document, including
retrospective checks. Its statistics must never acquire TRAIN_ONLY provenance.
"""
from __future__ import annotations

from collections import defaultdict

from ..composition.protocol import _array, _check, _enum, _int, _object
from ..io import digest
from .protocol import validate


_TEXT = {"type": "string", "pattern": r"\S", "maxLength": 1024}
_ID = {"type": "string", "pattern": r"^[A-Za-z][A-Za-z0-9_.-]{0,95}$"}
_FIELDS = ("brick_class", "owners", "signal_id", "source_name", "manufacturer_label", "unit_check")
_CHANNEL = _object({
    "id": _ID, "label_zh": _TEXT, "unit": _TEXT, "role": _TEXT,
    "nominal_export_hz": {"type": "number", "exclusiveMinimum": 0},
    "brick_class": _TEXT, "owners": _TEXT, "signal_id": _int(0, 2**53-1),
    "source_name": _TEXT, "manufacturer_label": _TEXT,
    "unit_check": {"anyOf": [_TEXT, {"const": None}]},
}, optional=_FIELDS)
_DECLARATION = _object({
    "relation": _ID, "basis": _ID, "inputs": _array(_ID, 1, 256, unique=True),
    "outputs": _array(_ID, 1, 256, unique=True),
})
_ENTRY = _object({
    **dict.fromkeys(("title", "origin", "purpose", "scale", "link", "data", "license", "verified",
                     "mechanism", "labels", "split", "task", "v9", "topology", "audit"), _TEXT),
    "id": _ID, "references": _array(_TEXT, 0, 32),
    "channels": _array(_CHANNEL, 1, 256), "relations": _array(_DECLARATION, 0, 2048),
    "exclude": _array(_TEXT, 0, 512, unique=True),
    "mask_together": _array(_array(_ID, 2, 256, unique=True), 0, 512),
}, optional=("topology", "purpose", "license", "v9", "audit", "references"))
_TOPOLOGY = _object({
    "schema": {"const": "phm.brick-projection.v1"}, "source": _TEXT, "note": _TEXT,
    "prefixes": _object({"bldg": _TEXT, "brick": _TEXT}),
    "nodes": _array(_object({"id": _ID, "kind": _enum("entity", "point"), "brick_class": _TEXT}), 2, 512),
    "edges": _array(_object({"source": _ID, "predicate": _enum("hasPoint", "hasPart"),
                             "target": _ID}), 1, 2048),
}, optional=("note", "prefixes"))

_ROLES = {
    **{k: k for k in ("sensor", "status", "command", "setpoint", "derived", "context", "unknown")},
    **dict.fromkeys(("物理观测", "温度", "压力", "模拟量", "电气输入", "部件温度"), "sensor"),
    "开关量": "status", "热边界": "context", "机械工况": "context", "工况": "context",
    "虚拟量": "derived", "效率指标": "derived",
}
# Coarse quantity names for unambiguous catalogue units. Preserve raw unit strings.
_QUANTITIES = {
    "°C": "temperature", "℃": "temperature", "°F": "temperature", "N·m": "torque",
    "bar": "pressure", "inH2O": "pressure", "V": "voltage", "A": "current",
    "GPM": "volume_flow", "L/min": "volume_flow", "mm/s": "speed", "m/s": "speed",
    "W": "power", "kW": "power", "rpm": "rotation_rate", "RPM": "rotation_rate",
    "0/1": "binary", "%": "ratio", "0–1": "ratio",
}
_METRO = "https://doi.org/10.24432/C5VW3R"

# A closed vocabulary. Never guess physical causality from suggestive text.
# Each tuple specifies the only admitted basis, predicate, evidence key and interpretation.
_RULES = {
    "derived_heat_balance_verify_unit_and_sign": (
        "published_point_dictionary", "derives", "dictionary",
        "按流量、回水温度、供水温度计算冷量。假定美制 GPM，回水减供水。物性与正负号待核对，仅供残差复核。"),
    "identical_on_audited_scenarios": (
        "observed", "alias", "audit", "仅已复核场景内逐点同值，不能推广至其他场景。"),
    "near_duplicate": (
        "documented_and_observed", "alias", "audit", "已复核数据的读数近似相同，不能推断是同一个传感器。"),
    "load_regime_association": (
        "documented_and_observed", "association", "audit", "加载状态、电流和阀门信号有关联，控制时序待复核。"),
    "common_cycle_mean_weak_increment_correlation": (
        "observed", "association", "audit", "整周期均值关联较强，周期内差分关联较弱。"),
    "same_timestamp_reconstruction": (
        "tested_association_not_causality", "association", "audit", "同刻估计对照涉及这些通道，不证明因果。"),
    "candidate_fast_to_slow_context": (
        "hypothesis_not_verified_topology", "association", "candidate", "跨采样率上下文候选，尚未核实安装点及传递路径。"),
    "oil_loop_candidate": (
        "hypothesis", "transfer", "candidate", "入口温度、转速、油压与油温的候选传递关系，需按工况验证。"),
    "thermal_boundary_and_loss_proxy": (
        "literature_informed_hypothesis", "transfer", "candidate", "由热边界及损耗代理量提出热传递假设，待识别热惯性。"),
}


def _unique(items, name):
    index = {x["id"]: x for x in items}
    if len({k.casefold() for k in index}) != len(items):
        raise ValueError("CATALOG_DUPLICATE_" + name)
    return index


def _inventory(entry, topology, channels, emit, evidence):
    """Preserve the many-to-many point ownership of the supplied Brick graph."""
    if topology is None:
        if "topology" in entry or any("owners" in x or "brick_class" in x for x in channels.values()):
            raise ValueError("CATALOG_TOPOLOGY_REQUIRED")
        key = "catalog_scope"
        while key.lower() in {k.lower() for k in channels}:
            key += "_"
        for target in channels:
            emit("measures", [key], [target], "dictionary", "仅标识目录收录范围，未指定物理安装位置。")
        return [dict(id=key, label="数据集测点范围", kind="scope")]

    _check(topology, _TOPOLOGY, "topology")
    nodes = _unique(topology["nodes"], "NODE")
    points = {k for k, n in nodes.items() if n["kind"] == "point"}
    if points != channels.keys():
        raise ValueError("CATALOG_BRICK_POINTS")
    evidence["brick"] = dict(id="brick", kind="document", scope="REFERENCE", source=topology["source"],
                             sha256=digest(topology), note="按 Brick 投影保留组成和测点归属。摘要绑定投影文件。")
    owners = defaultdict(set)
    seen = set()
    for edge in topology["edges"]:
        a, b, pred = edge["source"], edge["target"], edge["predicate"]
        if (a, b, pred) in seen or a not in nodes or b not in nodes or a in points or (
                (pred == "hasPoint") != (b in points)):
            raise ValueError("CATALOG_BRICK_EDGE")
        seen.add((a, b, pred))
        if pred == "hasPoint":
            owners[b].add(a)
            emit("measures", [a], [b], "brick", "Brick hasPoint 记录设备测点归属。")
        else:
            emit("contains", [a], [b], "brick", "Brick hasPart 记录系统组成。")
    for key, c in channels.items():
        if c.get("brick_class", nodes[key]["brick_class"]) != nodes[key]["brick_class"]:
            raise ValueError("CATALOG_BRICK_CLASS")
        if not owners[key] or ("owners" in c and sorted(c["owners"].split("|")) != sorted(owners[key])):
            raise ValueError("CATALOG_BRICK_OWNERS")
    return [dict(id=k, label=k.replace("_", " "), kind=n["brick_class"]) for k, n in nodes.items() if k not in points]


def _resolve(row, channels, emit):
    tag = row["relation"]
    rule = _RULES.get(tag)
    if rule is None or row["basis"] != rule[0]:
        raise ValueError("CATALOG_UNKNOWN_RELATION_OR_BASIS")
    _, kind, key, note = rule
    a, b = row["inputs"], row["outputs"]
    if not set(a+b).issubset(channels):
        raise ValueError("CATALOG_RELATION_CHANNEL")
    if tag == "common_cycle_mean_weak_increment_correlation":
        if set(a) != set(b) or len(a) < 2:
            raise ValueError("CATALOG_CYCLE_GROUP")
        a, b = a[:1], a[1:]
    args = {}
    if kind == "transfer":
        args["domain"] = "lubrication" if tag == "oil_loop_candidate" else "thermal"
    if kind == "derives":
        args["domain"] = "thermal"
        if len(a) != 3 or len(b) != 1 or channels[b[0]]["role"] != "derived":
            raise ValueError("CATALOG_HEAT_ROLES")
        # In particular, reject a silent reversal of the documented return and supply fields.
        if "CWL_SEC_LOAD" in b and a != ["CWL_SEC_CW_FLOW", "CWL_SEC_RW_TEMP", "CWL_SEC_SW_TEMP"]:
            raise ValueError("CATALOG_HEAT_ORDER")
        args["formula"] = dict(op="water_heat", sign=1, rho_kg_m3=1000.0, cp_j_kg_k=4184.0)
    emit(kind, a, b, key, f"{tag} · {note}", **args)


def from_catalog(entry, topology=None):
    """Convert one decoded entry. A declared topology must be supplied explicitly.

    No joins by row position, title similarity or identifier suffix are made.
    The original entry and optional topology remain unchanged.
    """
    _check(entry, _ENTRY, "catalog")
    channels = _unique(entry["channels"], "CHANNEL")
    excluded = set(entry["exclude"])
    if any(k not in channels and k.casefold() in {v.casefold() for v in channels} for k in excluded):
        raise ValueError("CATALOG_EXCLUDE_CASE")
    mapped = []
    for k, c in channels.items():
        role = _ROLES.get(c["role"], "unknown")
        if entry["data"] == _METRO and role == "status" and k in ("MPG", "DV_eletric"):
            role = "command"
        use = "exclude" if k in excluded or role == "derived" else (
            "review" if role == "unknown" or c.get("unit_check") else "input")
        mapped.append(dict(id=k, label=c["label_zh"], unit=c["unit"], hz=c["nominal_export_hz"],
                           role=role, use=use, source_type=c.get("brick_class", c["role"]),
                           quantity=_QUANTITIES.get(c["unit"], "unknown") if not c.get("unit_check")
                           else "unknown"))

    stamp = digest(entry)
    evidence = {}
    for key, kind, scope, source, note in (
        ("dictionary", "document", "REFERENCE", entry["data"], "字段字典与明示的计算依赖。"),
        ("audit", "observation", "RETROSPECTIVE", entry.get("audit", entry["data"]), entry["verified"]),
        ("candidate", "hypothesis", "PROPOSED", next(iter(entry.get("references", [])), entry["data"]),
         entry["mechanism"]),
        ("guard", "policy", "PROPOSED", entry["link"], entry["task"]),
    ):
        evidence[key] = dict(id=key, kind=kind, scope=scope, source=source, sha256=stamp,
                             note="摘要绑定目录条目。" + note)
    relations = []

    def emit(kind, left, right, key, note, **more):
        relations.append(dict(id=f"rel_{len(relations)+1:04d}", kind=kind, inputs=list(left),
                              outputs=list(right), evidence=[key], condition=entry["scale"], note=note, **more))

    entities = _inventory(entry, topology, channels, emit, evidence)
    for row in entry["relations"]:
        _resolve(row, channels, emit)
    if entry["data"] == _METRO and {"MPG", "TP3", "COMP"}.issubset(channels):
        emit("control", ["MPG", "TP3"], ["COMP"], "candidate",
             "加载启动信号与面板压力共同解释进气阀状态的候选控制关系，极性、阈值和时序待核实。", domain="pneumatic")
    for group in entry["mask_together"]:
        emit("mask", group[:1], group[1:], "guard", "按目录建议同步遮挡，避免从同组可见通道还原目标。")

    used = {k for r in relations for k in r["evidence"]}
    card = dict(schema="phm.autogen.mechanism.v1", id=entry["id"], title=entry["title"],
                context=f"{entry['origin']} · {entry['scale']}。{entry['labels']}", split=entry["split"],
                entities=entities, channels=mapped, evidence=[v for k, v in evidence.items() if k in used],
                relations=relations, exclude_fields=[k for k in entry["exclude"] if k not in channels])
    validate(card)
    return card
