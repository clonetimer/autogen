"""Compile a typed information graph and conservative same-instant visibility rules.

Relations keep their port lists and supporting claims. Only the leakage
analysis uses a projection; numerical hyperedges are never expanded into
independent physical transfers.
"""
from __future__ import annotations

from collections import Counter, defaultdict, deque
from copy import deepcopy

from ..io import digest
from .protocol import UNDIRECTED, require, validate
from .statistics import validate_observations


def seal(record):
    return {**record, "artifact_sha256": digest(record)}


def verify(record, schema):
    require(isinstance(record, dict) and record.get("schema") == schema and
            record.get("artifact_sha256") == digest({k: v for k, v in record.items()
                                                       if k != "artifact_sha256"}), "ARTIFACT_CHANGED")


def _status(relation, evidence):
    basis = {evidence[k]["kind"] for k in relation["evidence"]}
    if "policy" in basis:
        return "rule", "PROPOSED"
    if "hypothesis" in basis:
        return "proposed", "PROPOSED"
    if "observation" in basis:
        return "observed", "RETROSPECTIVE"
    return "documented", "REFERENCE"


def _import_observations(records, channels, edges, sources):
    validate_observations(records)
    ids, units = records["ids"], records["units"]
    require(all(k in channels and channels[k]["unit"] == u for k, u in zip(ids, units, strict=True)),
            "OBSERVATION_BINDING")
    require(len({channels[k]["hz"] for k in ids}) == 1, "OBSERVATION_CLOCK")
    key = "inferred.train"
    n = records["train_end"]
    sources[key] = dict(id=key, kind="observation", scope="TRAIN_ONLY",
                        source="observations.json", sha256=records["artifact_sha256"],
                        note=f"对齐输入前 {n} 行。成对排除缺测，增量不跨段。不据此认定因果。")
    for j, link in enumerate(records["links"]):
        edges.append(dict(id=f"inferred.pair_{j:04d}", kind=link["kind"], inputs=[link["left"]],
                          outputs=[link["right"]], evidence=[key], directed=False, status="observed",
                          scope="TRAIN_ONLY", metrics=deepcopy(link["metrics"]), note=link["note"],
                          condition=f"训练前缀 {n} 行，限所测时段及采集条件。"))


def _review(nodes, edges):
    owners, derivations = defaultdict(list), defaultdict(list)
    findings = []

    def flag(code, subject, note):
        findings.append(dict(code=code, subject=subject, note=note))

    for edge in edges:
        kind, key = edge["kind"], edge["id"]
        if kind == "measures":
            owners[edge["outputs"][0]].extend(edge["inputs"])
        if kind == "derives":
            derivations[edge["outputs"][0]].append(key)
            if "formula" in edge:
                flag("CHECK_FORMULA", key, "有计算定义，物性、单位、时间对齐和方向须另做残差核对。")
        if edge["status"] == "proposed":
            flag("UNVERIFIED", key, "保留候选关系。需要独立证据确认适用范围与方向。")
        if kind == "alias" and edge["scope"] == "RETROSPECTIVE":
            flag("POSTHOC_ALIAS", key, "全量统计仅供回顾，不能单独改变训练可见列。")
    for node in nodes:
        key = node["id"]
        if node["type"] == "entity":
            if node["kind"] == "scope":
                flag("LOGICAL_SCOPE", key, "仅有数据集归属，未提供实际安装拓扑。")
            continue
        if not owners[key]:
            flag("UNBOUND", key, "未绑定设备，不按名称猜测安装点。")
        if len(set(owners[key])) > 1:
            flag("SHARED_POINT", key, "多设备共用测点，保留同一节点，不复制为多路独立观测。")
        if node["role"] == "derived" and len(derivations[key]) != 1:
            flag("DERIVATION_AMBIGUOUS", key, "计算来源未提供或有多个定义。禁止用于自动重建。")
        if node["use"] == "review":
            flag("CHECK_CHANNEL", key, "字段含义或单位待核实，暂不作为模型输入。")
    return findings


def build(card, observations=None):
    """Create a fresh graph. No file access and no mutation of input documents."""
    validate(card)
    card = deepcopy(card)
    sources = {s["id"]: s for s in card["evidence"]}
    channels = {c["id"]: c for c in card["channels"]}
    nodes = [dict(type=t, **record) for t in ("entity", "channel")
             for record in card["entities" if t == "entity" else "channels"]]
    edges = []
    for relation in card["relations"]:
        status, scope = _status(relation, sources)
        edges.append(dict(**relation, directed=relation["kind"] not in UNDIRECTED,
                          status=status, scope=scope))
    if observations is not None:
        _import_observations(observations, channels, edges, sources)
    review = _review(nodes, edges)
    return seal(dict(
        schema="phm.autogen.information-graph.v1", id=card["id"], title=card["title"],
        context=card["context"], split=card["split"], card_sha256=digest(card),
        observations_sha256=None if observations is None else observations["artifact_sha256"],
        observed_channels=[] if observations is None else list(observations["ids"]),
        nodes=nodes, evidence=list(sources.values()), edges=edges, review=review,
        exclude_fields=card["exclude_fields"], production_approved=False,
        counts=dict(entities=len(card["entities"]), channels=len(channels),
                    edges=len(edges), by_kind=dict(Counter(e["kind"] for e in edges)),
                    by_scope=dict(Counter(e["scope"] for e in edges)))))


def _closure(seed, adjacency):
    queue = deque([seed])
    visited, reasons = {seed}, set()
    while queue:
        for neighbor, key in adjacency[queue.popleft()]:
            if neighbor not in visited:
                reasons.add(key)
                visited.add(neighbor)
                queue.append(neighbor)
    return visited, sorted(reasons)


def policy(graph):
    """Suggest input eligibility for each same-time reconstruction, never an online approval.

    Allowed names are an upper bound. The caller must intersect them with
    actually aligned, available columns and re-test the information gate.
    """
    verify(graph, "phm.autogen.information-graph.v1")
    records = [n for n in graph["nodes"] if n["type"] == "channel"]
    ids = [r["id"] for r in records]
    excluded = {r["id"] for r in records if r["use"] == "exclude"}
    held = {r["id"] for r in records if r["use"] == "review" or r["role"] == "unknown"}
    held.update(r["subject"] for r in graph["review"] if r["code"] == "DERIVATION_AMBIGUOUS")
    held -= excluded
    mirrors = defaultdict(list)
    alias = defaultdict(list)
    dependency = defaultdict(list)
    for edge in graph["edges"]:
        kind, key = edge["kind"], edge["id"]
        if kind == "mask" or (kind == "alias" and edge["scope"] in ("TRAIN_ONLY", "REFERENCE")):
            # A group is one undirected hyperedge. A star suffices to preserve reachability.
            first, *rest = edge["inputs"] + edge["outputs"]
            for other in rest:
                mirrors[first].append((other, key))
                mirrors[other].append((first, key))
                if kind == "alias":
                    alias[first].append((other, key))
                    alias[other].append((first, key))
        elif kind == "derives" and not edge.get("lag_steps"):
            for k in edge["inputs"] + [p["channel"] for p in edge.get("when", [])]:
                dependency[k].append((edge["outputs"][0], key))
    adjacency = {k: mirrors[k]+dependency[k] for k in ids}
    # Forbid indirect copies of globally excluded channels. A general joint
    # mask does not imply interchangeability. Also withhold numerical descendants.
    proxies = {k: alias[k]+dependency[k] for k in ids}
    implicit, reason_ids = set(), set()
    for key in sorted(held | excluded):
        related, links = _closure(key, proxies)
        implicit.update(related - excluded - held)
        reason_ids.update(links)
    held.update(implicit)
    derived = {n["id"] for n in records if n["role"] == "derived"}
    groups, done, targets = [], set(), []
    for key in ids:
        if key not in done and mirrors[key]:
            group, _ = _closure(key, mirrors)
            groups.append(sorted(group))
            done.update(group)
        reach, reasons = _closure(key, adjacency)
        blocked = reach | excluded | held
        if key in excluded or key in held or key in derived:
            state = "excluded" if key in excluded else "review"
            blocked = set(ids)
        else:
            state = "ready" if len(blocked) < len(ids) else "no_inputs"
        targets.append(dict(channel=key, blocked=sorted(blocked), allowed=[n for n in ids if n not in blocked],
                            reason_edges=reasons, state=state))
    return seal(dict(schema="phm.autogen.mechanism-policy.v1", id=graph["id"],
                     graph_sha256=graph["artifact_sha256"], scope="same_timestamp_reconstruction",
                     excluded=sorted(excluded), review_only=sorted(held), mask_groups=sorted(groups),
                     indirect_holds=sorted(implicit), global_reason_edges=sorted(reason_ids),
                     exclude_fields=list(graph["exclude_fields"]), targets=targets, production_approved=False))
