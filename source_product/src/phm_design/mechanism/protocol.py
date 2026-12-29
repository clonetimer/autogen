"""Versioned, closed knowledge cards. No Python expressions or network resolution."""
from __future__ import annotations

from graphlib import CycleError, TopologicalSorter

from ..composition.protocol import _array, _check, _document, _enum, _int, _object
from ..industrial_contracts.contracts import IDENT
from .equations import check_units


UNDIRECTED = frozenset({"alias", "association", "mask"})
TYPES = ("contains", "measures", "transfer", "control", "derives", "association", "alias", "mask")
SCOPES = {"document": "REFERENCE", "observation": "RETROSPECTIVE",
          "hypothesis": "PROPOSED", "policy": "PROPOSED"}


def schema():
    """Draft 2020-12 describes syntax. validate additionally checks references, types and DAGs."""
    key = {"type": "string", "pattern": IDENT.pattern}
    text = {"type": "string", "pattern": r"\S", "maxLength": 1024}
    positive = {"type": "number", "exclusiveMinimum": 0, "maximum": 1e12}
    entity = _object(dict(id=key, label=text, kind=text))
    channel = _object(dict(id=key, label=text, unit={**text, "maxLength": 64}, hz=positive,
                           role=_enum("sensor", "status", "command", "setpoint", "derived",
                                      "context", "unknown"), use=_enum("input", "review", "exclude"),
                           quantity=key, source_type=text), optional=("quantity", "source_type"))
    source = _object(dict(id=key, kind=_enum(*SCOPES), source=text,
                          scope=_enum("REFERENCE", "RETROSPECTIVE", "PROPOSED"), note=text,
                          sha256={"type": "string", "pattern": "^[a-f0-9]{64}$"}), optional=("sha256",))
    formula = {"anyOf": [
        _object(dict(op=_enum("water_heat"), sign={"type": "integer", "enum": [-1, 1]},
                     rho_kg_m3=positive, cp_j_kg_k=positive)),
        _object(dict(op=_enum("difference", "sum", "temperature_span", "dc_power"))),
    ]}
    predicate = _object(dict(channel=key, op=_enum("eq", "gt", "ge", "lt", "le"),
                             value={"type": "number", "minimum": -1e12, "maximum": 1e12},
                             unit={**text, "maxLength": 64}))
    ports = _array(key, 1, 256, unique=True)
    relation = _object(dict(id=key, kind=_enum(*TYPES), inputs=ports, outputs=ports,
                            evidence=_array(key, 1, 32, unique=True), condition=text, note=text,
                            lag_steps=_int(0, 1000000), formula=formula, domain=key,
                            when=_array(predicate, 1, 16)), optional=("lag_steps", "formula", "domain", "when"))
    return _document("mechanism", "工业设备机理知识与证据", dict(
        id=key, title=text, context=text, split=text, entities=_array(entity, 1, 512),
        channels=_array(channel, 1, 256), evidence=_array(source, 1, 1024),
        relations=_array(relation, 0, 4096), exclude_fields=_array(text, 0, 512, unique=True)))


def require(condition, code, subject=""):
    if not condition:
        raise ValueError("MECHANISM_" + code + (": " + subject if subject else ""))


def _index(records, kind):
    keys = [item["id"].casefold() for item in records]
    require(len(keys) == len(set(keys)), "DUPLICATE_" + kind)
    require(not any(k.startswith("inferred.") for k in keys), "RESERVED_PREFIX")
    return {r["id"]: r for r in records}


def _sources(edge, sources):
    key, kind = edge["id"], edge["kind"]
    require(set(edge["evidence"]) <= sources.keys(), "MISSING_EVIDENCE", key)
    basis = {sources[s]["kind"] for s in edge["evidence"]}
    if kind == "mask":
        require(basis == {"policy"}, "MASK_NEEDS_POLICY", key)
    else:
        require("policy" not in basis, "POLICY_AS_FACT", key)
    if kind not in UNDIRECTED:
        require(bool(basis & {"document", "hypothesis"}), "OBSERVATION_AS_MECHANISM", key)


def validate(card):
    """Validate a card without mutating it. TRAIN_ONLY observations use a separate checked API."""
    try:
        _check(card, schema(), "mechanism")
    except ValueError as exc:
        if "/formula" in str(exc) and "WIDTH" in str(exc):
            raise ValueError("MECHANISM_FORMULA_SPEC") from exc
        raise
    entities = _index(card["entities"], "ENTITY")
    channels = _index(card["channels"], "CHANNEL")
    nodes = _index(card["entities"]+card["channels"], "NODE")
    sources = _index(card["evidence"], "EVIDENCE")
    _index(card["relations"], "RELATION")
    reserved = {n.casefold() for n in card["exclude_fields"]}
    require(len(reserved) == len(card["exclude_fields"]), "DUPLICATE_METADATA")
    require(not reserved.intersection(n.casefold() for n in channels), "USE_CHANNEL_POLICY")
    for key, evidence in sources.items():
        require(evidence["scope"] == SCOPES[evidence["kind"]], "EVIDENCE_SCOPE", key)
    for key, channel in channels.items():
        require(channel["role"] != "unknown" or channel["use"] != "input", "UNKNOWN_AS_INPUT", key)
    hier, numerics = TopologicalSorter(), TopologicalSorter()
    for edge in card["relations"]:
        key, kind = edge["id"], edge["kind"]
        ins, outs = edge["inputs"], edge["outputs"]
        involved = set(ins + outs)
        require(involved <= nodes.keys(), "MISSING_NODE", key)
        require(not set(ins).intersection(outs), "SELF_EDGE", key)
        require("formula" not in edge or kind == "derives", "FORMULA_KIND", key)
        if "lag_steps" in edge:
            require(kind in ("transfer", "control", "derives") and involved <= channels.keys()
                    and len({channels[n]["hz"] for n in involved}) == 1, "LAG_CLOCK", key)
        predicates = edge.get("when", [])
        if predicates:
            require("formula" in edge or kind in ("control", "transfer"), "CONDITION_KIND", key)
            for rule in predicates:
                k = rule["channel"]
                require(k in channels and rule["unit"] == channels[k]["unit"] and k not in outs,
                        "CONDITION_PORT", key)
                if "formula" in edge:
                    require(channels[k]["hz"] == channels[outs[0]]["hz"], "CONDITION_CLOCK", key)
        _sources(edge, sources)
        if kind in ("contains", "measures"):
            require(len(ins) == len(outs) == 1 and ins[0] in entities
                    and outs[0] in (entities if kind == "contains" else channels), "PORT_TYPE", key)
            if kind == "contains":
                hier.add(outs[0], ins[0])
        elif kind in ("transfer", "control"):
            require(involved <= entities.keys() or involved <= channels.keys(), "PORT_TYPE", key)
            if kind == "control" and ins[0] in channels:
                require(any(channels[n]["role"] in ("command", "status", "setpoint") for n in ins),
                        "CONTROL_PORT", key)
        else:
            require(involved <= channels.keys(), "PORT_TYPE", key)
            if kind == "alias":
                require(len(involved) == 2 and len({channels[n]["unit"] for n in involved}) == 1
                        and len({channels[n]["hz"] for n in involved}) == 1, "ALIAS_SIGNATURE", key)
            if kind == "derives":
                require(len(outs) == 1 and channels[outs[0]]["role"] == "derived", "DERIVED_OUTPUT", key)
                if not edge.get("lag_steps"):
                    numerics.add(outs[0], *ins, *(p["channel"] for p in predicates))
                if "formula" in edge:
                    require(len({channels[n]["hz"] for n in involved}) == 1 and not edge.get("lag_steps"),
                            "FORMULA_CLOCK", key)
                    check_units(edge["formula"], [channels[n]["unit"] for n in ins], channels[outs[0]]["unit"])
    for name, graph in (("CONTAINMENT", hier), ("DERIVATION", numerics)):
        try:
            graph.prepare()
        except CycleError as exc:
            raise ValueError("MECHANISM_" + name + "_CYCLE") from exc
    return card
