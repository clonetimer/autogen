"""Bind mechanism-graph identities and reviewed evidence to component decisions.

This adapter consumes the V10 mechanism-card contract. It does not authenticate
external documents or infer causal meaning from graph structure.
"""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import re
from typing import Any, Mapping, Sequence

from .mechanism_component import ComponentSpec, MatchDecision, match_component


class GraphBindingError(ValueError):
    """Raised when a mechanism graph cannot be safely bound to a design."""


_SHA256 = re.compile(r"^[a-f0-9]{64}$")
_ALLOWED_SCHEMAS = {"phm.autogen.mechanism.v1"}


def _canonical_digest(value: Mapping[str, Any]) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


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
    if graph.get("schema") not in _ALLOWED_SCHEMAS:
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

    if len(selected_channel_ids) != len(set(selected_channel_ids)):
        raise GraphBindingError("DUPLICATE_SELECTED_CHANNEL_ID")
    if len(selected_relation_ids) != len(set(selected_relation_ids)):
        raise GraphBindingError("DUPLICATE_SELECTED_RELATION_ID")
    if isinstance(requested_information_needs, (str, bytes)) or not all(
        isinstance(item, str) and item for item in requested_information_needs
    ):
        raise GraphBindingError("INVALID_INFORMATION_NEEDS")
    if not isinstance(resource_limits, Mapping):
        raise GraphBindingError("RESOURCE_LIMITS_MUST_BE_OBJECT")

    selected_channels = tuple(sorted(set(selected_channel_ids)))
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

    selected_relations = tuple(sorted(set(selected_relation_ids)))
    if not selected_relations:
        raise GraphBindingError("NO_RELATIONS_SELECTED")
    relation_kinds: set[str] = set()
    evidence_kinds: set[str] = set()
    accepted_evidence_ids: set[str] = set()
    for relation_id in selected_relations:
        relation = relations.get(relation_id)
        if relation is None:
            raise GraphBindingError(f"UNKNOWN_RELATION:{relation_id}")
        inputs, outputs = relation.get("inputs"), relation.get("outputs")
        if not isinstance(inputs, list) or not isinstance(outputs, list):
            raise GraphBindingError(f"INVALID_RELATION_ENDPOINTS:{relation_id}")
        endpoints = inputs + outputs
        if not endpoints or any(node not in known_nodes for node in endpoints):
            raise GraphBindingError(f"UNRESOLVED_RELATION_ENDPOINT:{relation_id}")
        if any(node not in selected_channels for node in endpoints if node in channels):
            raise GraphBindingError(f"RELATION_USES_UNSELECTED_CHANNEL:{relation_id}")
        relation_evidence = relation.get("evidence")
        if not isinstance(relation_evidence, list) or not relation_evidence:
            raise GraphBindingError(f"RELATION_EVIDENCE_REQUIRED:{relation_id}")
        relation_has_reviewed_evidence = False
        for evidence_id in relation_evidence:
            item = evidence.get(evidence_id)
            if item is None:
                raise GraphBindingError(f"UNRESOLVED_EVIDENCE:{relation_id}:{evidence_id}")
            # Proposed hypotheses cannot satisfy a reviewed evidence gate.
            if item.get("scope") != "REFERENCE" or item.get("kind") not in {"document", "observation"}:
                continue
            relation_has_reviewed_evidence = True
            accepted_evidence_ids.add(evidence_id)
            evidence_kinds.add(item["kind"])
        # Evidence is bound per edge: a document on an unrelated edge cannot
        # upgrade a hypothesis-only control/transfer edge.
        if relation_has_reviewed_evidence:
            relation_kinds.add(str(relation.get("kind", "")))

    if not requested_information_needs:
        raise GraphBindingError("INFORMATION_NEEDS_REQUIRED")
    decision = match_component(
        spec,
        information_needs=requested_information_needs,
        relation_kinds=relation_kinds,
        evidence_kinds=evidence_kinds,
        task=task,
        channel_count=len(selected_channels),
        sample_count=sample_count,
        resource_limits=resource_limits,
    )
    graph_digest = _canonical_digest(graph)
    receipt = {
        "schema": "phm.autogen.mechanism-component-match-receipt.v1",
        "status": "ELIGIBLE" if decision.eligible else "REFUSED",
        "component_id": spec.component_id,
        "graph_id": graph.get("id"),
        "graph_digest_sha256": graph_digest,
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
    receipt["receipt_digest_sha256"] = _canonical_digest(receipt)
    return decision, receipt
