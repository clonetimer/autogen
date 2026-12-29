"""Infer design candidates from a validated V10 card and a single TRAIN prefix.

Never accept a caller-edited information graph or promote retrospective links.
Candidate status is about eligibility, not predictive utility.
"""
from __future__ import annotations

from collections import defaultdict
import math
from typing import Mapping

import numpy as np

from .io import digest
from .mechanism import compile_case
from .mechanism_component import match_component
from .mechanism_components import default_component_registry


def _visible(case, task, target):
    graph, policy = case["graph.json"], case["policy.json"]
    if task == "reconstruction":
        rule = next((r for r in policy["targets"] if r["channel"] == target), None)
        if not rule or rule["state"] != "ready" or target not in graph["observed_channels"]:
            raise ValueError("RECONSTRUCTION_TARGET_UNAVAILABLE")
        allowed = set(rule["allowed"])
    else:
        if target is not None:
            raise ValueError("TARGET_ONLY_FOR_RECONSTRUCTION")
        allowed = set(graph["observed_channels"]) - set(policy["excluded"] + policy["review_only"])
    return [c for c in graph["observed_channels"] if c in allowed]


def _proposals(case, visible, values):
    """Yield (need, channels, supporting edges, support, extra refusals).

    Only a documented edge and an observation on its own ports may jointly
    support a need. A matching label on another relation is insufficient.
    """
    graph = case["graph.json"]
    index = {k: i for i, k in enumerate(graph["observed_channels"])}
    visible = set(visible)
    channels = {n["id"]: n for n in graph["nodes"] if n["type"] == "channel"}
    logical = {r["subject"] for r in graph["review"] if r["code"] == "LOGICAL_SCOPE"}
    checks = {r["edge"]: r for r in case["checks.json"]["results"]}
    documented = [e for e in graph["edges"] if e["scope"] == "REFERENCE"]
    observed = {}
    for edge in graph["edges"]:
        if edge["scope"] != "TRAIN_ONLY":
            continue
        ports = edge["inputs"] + edge["outputs"]
        if not visible.issuperset(ports):
            continue
        observed[frozenset(ports)] = edge
        m = edge["metrics"]
        if edge["kind"] == "association" and m["scale"] in ("increment", "both"):
            yield "transient", ports, [edge], m["difference_pairs"], []
            if m["scale"] == "both":
                yield "multi_scale", ports, [edge], m["difference_pairs"], []

    def count(ports):
        return int(np.isfinite(values[:, [index[k] for k in ports]]).all(axis=1).sum())

    owners = defaultdict(list)
    for edge in documented:
        if edge["kind"] == "measures" and edge["outputs"][0] in visible:
            owners[edge["inputs"][0]].append(edge)

    for edge in documented:
        kind = edge["kind"]
        if kind == "contains":
            # Require two distinct measurements attached to the same child.
            members = owners[edge["outputs"][0]]
            ports = sorted({item["outputs"][0] for item in members})
            if len(ports) >= 2:
                reasons = ["LOGICAL_SCOPE"] if logical.intersection(edge["inputs"] + edge["outputs"]) else []
                yield "equipment_topology", ports, [edge, *members], count(ports), reasons
            continue
        if kind not in ("transfer", "control", "alias", "derives"):
            continue
        ports = edge["inputs"] + edge["outputs"]
        guard = [p["channel"] for p in edge.get("when", [])]
        if not visible.issuperset(ports + guard):
            continue
        pair = observed.get(frozenset(ports))
        if kind == "alias":
            supported = pair is not None and pair["kind"] == "alias"
            yield ("redundancy", ports, [edge, pair] if supported else [edge],
                   pair["metrics"]["pairs"] if supported else 0, [])
        elif kind == "derives":
            check = checks.get(edge["id"])
            op = edge.get("formula", {}).get("op")
            reasons = []
            if op not in ("difference", "sum", "temperature_span"):
                reasons.append("NO_SUPPORTED_FORMULA")
            elif op == "temperature_span" and channels[ports[0]]["unit"] in ("°F", "degF"):
                reasons.append("EXPLICIT_UNIT_CONVERSION_REQUIRED")
            rows = check["rows"] if check else 0
            names = list(dict.fromkeys(ports + guard))
            yield "numeric_derivation", names, [edge], rows, reasons
            # The observation here is the aligned, condition-filtered TRAIN
            # formula check for this edge, never an arbitrary association.
            gap = check and check["mae"] is not None and check["mae"] > 0
            yield ("mechanism_observation_gap", names, [edge], rows,
                   reasons if gap else [*reasons, "NO_OBSERVED_RESIDUAL"])
        else:
            reasons = []
            if edge.get("lag_steps") or guard:
                reasons.append("EXPLICIT_TEMPORAL_OR_CONDITION_ADAPTER_REQUIRED")
            if kind == "control":
                yield "control_response", ports, [edge], count(ports), reasons
            elif edge.get("domain") == "thermal" or (pair and pair["metrics"]["scale"] == "slow"):
                support = [edge, pair] if pair and pair["metrics"]["scale"] == "slow" else [edge]
                yield "slow_dynamics", ports, support, count(ports), reasons


def select_components(card, sample, *, task, data_role, resource_limits,
                      target=None, expected_train_sha256=None):
    """Recompute V10 evidence from csv_sample-compatible data, then match needs.

    The caller owns the fold boundary. Supply expected_train_sha256 from an
    independent manifest to pin the exact prefix when replaying a design.
    """
    if data_role != "TRAIN":
        raise ValueError("DESIGN_ROLE_MUST_BE_TRAIN")
    registry = default_component_registry().list()
    if not any(task in s.supported_tasks for s in registry):
        raise ValueError("UNSUPPORTED_TASK")
    if not isinstance(resource_limits, Mapping) or any(
        not isinstance(k, str) or type(v) not in (int, float) or not math.isfinite(v) or v < 0
        for k, v in resource_limits.items()
    ):
        raise ValueError("INVALID_RESOURCE_LIMITS")
    if sample is None:
        raise ValueError("TRAIN_SAMPLE_REQUIRED")
    case = compile_case(card, sample)
    graph, observations = case["graph.json"], case["observations.json"]
    if expected_train_sha256 is not None and expected_train_sha256 != observations["train_sha256"]:
        raise ValueError("TRAIN_PREFIX_MISMATCH")
    inputs = _visible(case, task, target)
    values = np.asarray(sample[2][:observations["train_end"]])
    candidates = []
    for need, ports, edges, rows, reasons in _proposals(case, inputs, values):
        docs = [e for e in edges if e["scope"] == "REFERENCE"]
        evidence = set()
        if docs:
            evidence.add("document")
        if any(e["scope"] == "TRAIN_ONLY" for e in edges):
            evidence.add("observation")
        checked = need == "mechanism_observation_gap" and "NO_OBSERVED_RESIDUAL" not in reasons
        if checked:
            evidence.add("observation")
        for spec in registry:
            if need not in spec.capabilities:
                continue
            decision = match_component(
                spec, information_needs=[need], relation_kinds=[e["kind"] for e in docs],
                evidence_kinds=evidence, task=task, channel_count=len(ports), sample_count=rows,
                resource_limits=resource_limits,
            )
            refusals = sorted(set(reasons).union(decision.refusals))
            bindings = [dict(relation_id=e["id"], scope=e["scope"], evidence_ids=e["evidence"])
                        for e in edges]
            if checked:
                bindings.append(dict(relation_id=edges[0]["id"], scope="TRAIN_ONLY",
                                     evidence_ids=["checks.json"]))
            candidates.append(dict(
                component_id=spec.component_id, need=need, channels=ports,
                relation_ids=[e["id"] for e in edges], bindings=bindings, sample_count=rows,
                status="REFUSED" if refusals else "ELIGIBLE", refusals=refusals,
            ))
    considered = {c["component_id"] for c in candidates}
    result = dict(
        schema="phm.autogen.mechanism-selection.v1", data_role=data_role, task=task,
        target=target, input_channels=inputs, resource_limits=dict(resource_limits),
        graph_sha256=graph["artifact_sha256"], card_sha256=graph["card_sha256"],
        observations_sha256=observations["artifact_sha256"], train_sha256=observations["train_sha256"],
        policy_sha256=case["policy.json"]["artifact_sha256"],
        checks_sha256=case["checks.json"]["artifact_sha256"],
        candidates=candidates,
        unmatched=[s.component_id for s in registry if s.component_id not in considered],
        training_performed=False, production_approved=False,
    )
    return {**result, "plan_sha256": digest(result)}
