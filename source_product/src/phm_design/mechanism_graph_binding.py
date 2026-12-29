"""Bind mechanism-graph identities and reviewed evidence to component decisions.

This entry point accepts a complete V10 knowledge card. Only documented
REFERENCE edges can support a design. TRAIN_ONLY observations require the
separate training evidence path. External documents are not authenticated.
"""
from __future__ import annotations

from dataclasses import asdict, replace
import re
from typing import Any, Mapping, Sequence

from . import mechanism
from .io import digest
from .mechanism_component import ComponentSpec, MatchDecision, match_component


class GraphBindingError(ValueError):
    """Raised when a mechanism graph cannot be safely bound to a design."""


_SHA256 = re.compile(r"^[a-f0-9]{64}$")


def _index_unique(items: Any, field: str) -> dict[str, dict[str, Any]]:
    if not isinstance(items, list):
        raise GraphBindingError(f"{field.upper()}_MUST_BE_LIST")
    result: dict[str, dict[str, Any]] = {}
    for item in items:
        if not isinstance(item, dict):
            raise GraphBindingError(f"{field.upper()}_ITEM_MUST_BE_OBJECT")
        item_id = item.get("id")
        if not isinstance(item_id, str) or not item_id:
            raise GraphBindingError(f"{field.upper()}_ID_REQUIRED")
        if item_id in result:
            raise GraphBindingError(f"DUPLICATE_{field.upper()}_ID:{item_id}")
        result[item_id] = item
    return result


def _selected_ids(ids: Sequence[str], field: str) -> tuple[str, ...]:
    if (not isinstance(ids, Sequence) or isinstance(ids, (str, bytes))
            or not all(isinstance(item, str) and item for item in ids)):
        raise GraphBindingError(f"INVALID_SELECTED_{field}_ID")
    if len(ids) != len(set(ids)):
        raise GraphBindingError(f"DUPLICATE_SELECTED_{field}_ID")
    return tuple(sorted(ids))


def _bind_relations(
    compiled: Mapping[str, Any], selected_relations: Sequence[str], selected_channels: Sequence[str],
) -> list[dict[str, Any]]:
    edges = {edge["id"]: edge for edge in compiled["edges"]}
    logical = {r["subject"] for r in compiled["review"] if r["code"] == "LOGICAL_SCOPE"}
    bindings = []
    for relation_id in selected_relations:
        edge = edges[relation_id]
        if any(rule["channel"] not in selected_channels for rule in edge.get("when", [])):
            raise GraphBindingError(f"RELATION_USES_UNSELECTED_CHANNEL:{relation_id}")
        # V10 assigns the scope to the entire edge, including mixed evidence.
        documented = edge["scope"] == "REFERENCE" and edge["status"] == "documented"
        logical_only = bool(logical.intersection(edge["inputs"] + edge["outputs"]))
        ids = sorted(edge["evidence"])
        bindings.append({
            "relation_id": relation_id,
            "kind": edge["kind"],
            "scope": edge["scope"],
            "status": edge["status"],
            "evidence_ids": ids,
            "logical_scope": logical_only,
            "accepted_evidence_ids": ids if documented and not logical_only else [],
        })
    return bindings


def match_graph_component(
    graph: Mapping[str, Any],
    spec: ComponentSpec,
    *,
    requested_information_needs: Sequence[str],
    selected_channel_ids: Sequence[str],
    selected_relation_ids: Sequence[str],
    data_role: str,
    split_digest: str,
    sample_count: int,
    task: str,
    resource_limits: Mapping[str, float],
) -> tuple[MatchDecision, dict[str, Any]]:
    """Match one component and return a graph/evidence-bound audit receipt.

    Only TRAIN is accepted for design. FINAL and validation roles are never
    passed to the matcher. The caller supplies the split digest from its
    independently governed dataset manifest.
    """
    if not isinstance(graph, Mapping):
        raise GraphBindingError("GRAPH_MUST_BE_OBJECT")
    if graph.get("schema") != "phm.autogen.mechanism.v1":
        raise GraphBindingError("UNSUPPORTED_MECHANISM_GRAPH_SCHEMA")
    if data_role != "TRAIN":
        raise GraphBindingError("DESIGN_ROLE_MUST_BE_TRAIN")
    if not isinstance(split_digest, str) or not _SHA256.fullmatch(split_digest):
        raise GraphBindingError("INVALID_SPLIT_DIGEST")

    entities = _index_unique(graph.get("entities"), "entity")
    channels = _index_unique(graph.get("channels"), "channel")
    evidence = _index_unique(graph.get("evidence"), "evidence")
    relations = _index_unique(graph.get("relations", []), "relation")
    namespace_collisions = set(entities) & set(channels)
    if namespace_collisions:
        raise GraphBindingError(
            f"CROSS_NAMESPACE_ID_COLLISION:{','.join(sorted(namespace_collisions))}"
        )
    known_nodes = set(entities) | set(channels)

    selected_channels = _selected_ids(selected_channel_ids, "CHANNEL")
    selected_relations = _selected_ids(selected_relation_ids, "RELATION")
    if (not isinstance(requested_information_needs, Sequence)
            or isinstance(requested_information_needs, (str, bytes))
            or not all(isinstance(item, str) and item for item in requested_information_needs)):
        raise GraphBindingError("INVALID_INFORMATION_NEEDS")
    if not isinstance(resource_limits, Mapping):
        raise GraphBindingError("RESOURCE_LIMITS_MUST_BE_OBJECT")

    if not selected_channels:
        raise GraphBindingError("NO_CHANNELS_SELECTED")
    for channel_id in selected_channels:
        channel = channels.get(channel_id)
        if channel is None:
            raise GraphBindingError(f"UNKNOWN_CHANNEL:{channel_id}")
        if channel.get("use") != "input":
            raise GraphBindingError(f"CHANNEL_NOT_LEGAL_INPUT:{channel_id}")
        if channel.get("role") == "unknown":
            raise GraphBindingError(f"UNKNOWN_CHANNEL_ROLE:{channel_id}")

    if not selected_relations:
        raise GraphBindingError("NO_RELATIONS_SELECTED")
    for relation_id in selected_relations:
        relation = relations.get(relation_id)
        if relation is None:
            raise GraphBindingError(f"UNKNOWN_RELATION:{relation_id}")
        inputs, outputs = relation.get("inputs"), relation.get("outputs")
        if not isinstance(inputs, list) or not isinstance(outputs, list):
            raise GraphBindingError(f"INVALID_RELATION_ENDPOINTS:{relation_id}")
        endpoints = inputs + outputs
        if not endpoints or any(not isinstance(node, str) or node not in known_nodes for node in endpoints):
            raise GraphBindingError(f"UNRESOLVED_RELATION_ENDPOINT:{relation_id}")
        if any(node not in selected_channels for node in endpoints if node in channels):
            raise GraphBindingError(f"RELATION_USES_UNSELECTED_CHANNEL:{relation_id}")
        relation_evidence = relation.get("evidence")
        if not isinstance(relation_evidence, list) or not relation_evidence:
            raise GraphBindingError(f"RELATION_EVIDENCE_REQUIRED:{relation_id}")
        for evidence_id in relation_evidence:
            if not isinstance(evidence_id, str) or evidence_id not in evidence:
                raise GraphBindingError(f"UNRESOLVED_EVIDENCE:{relation_id}:{evidence_id}")

    if not requested_information_needs:
        raise GraphBindingError("INFORMATION_NEEDS_REQUIRED")
    # Preserve the specific selection errors above. build() calls V10 validate()
    # on the entire card, including sources and relations outside the selection.
    try:
        compiled = mechanism.build(graph)
    except ValueError as exc:
        raise GraphBindingError(f"INVALID_MECHANISM_CARD:{exc}") from exc
    bindings = _bind_relations(compiled, selected_relations, selected_channels)
    documented_kinds = {b["kind"] for b in bindings if b["accepted_evidence_ids"]}
    # A document for a different kind cannot supply a missing relation's evidence.
    documents_cover_requirements = bool(documented_kinds) and spec.required_relations <= documented_kinds
    decision = match_component(
        spec,
        information_needs=requested_information_needs,
        relation_kinds=documented_kinds,
        evidence_kinds={"document"} if documents_cover_requirements else set(),
        task=task,
        channel_count=len(selected_channels),
        sample_count=sample_count,
        resource_limits=resource_limits,
    )
    # Even a second edge of the same kind needs its own documented basis.
    refused = [("LOGICAL_SCOPE:" if b["logical_scope"] else "RELATION_NOT_REFERENCE:")
               + b["relation_id"] for b in bindings if not b["accepted_evidence_ids"]]
    if refused:
        decision = replace(decision, eligible=False, score=0.0,
                           refusals=tuple(sorted((*decision.refusals, *refused))))
    accepted_evidence_ids = {key for b in bindings for key in b["accepted_evidence_ids"]}
    receipt = {
        "schema": "phm.autogen.mechanism-component-match-receipt.v1",
        "status": "ELIGIBLE" if decision.eligible else "REFUSED",
        "component_id": spec.component_id,
        "graph_id": graph.get("id"),
        "graph_digest_sha256": compiled["card_sha256"],
        "compiled_graph_sha256": compiled["artifact_sha256"],
        "relation_bindings": bindings,
        "selected_channel_ids": list(selected_channels),
        "selected_relation_ids": list(selected_relations),
        "accepted_evidence_ids": sorted(accepted_evidence_ids),
        "information_needs": sorted(set(requested_information_needs)),
        "data_role": data_role,
        "split_digest_sha256": split_digest,
        "sample_count": sample_count,
        "task": task,
        "resource_limits": dict(sorted(resource_limits.items())),
        "decision": asdict(decision),
        "external_source_authentication": False,
        "training_performed": False,
        "production_approved": False,
    }
    receipt["receipt_digest_sha256"] = digest(receipt)
    return decision, receipt
