import hashlib
import json

import pytest

from phm_design.mechanism_component import ContractError
from phm_design.mechanism_components import default_component_registry
from phm_design.mechanism_graph_binding import GraphBindingError, match_graph_component


def _graph(relation_kind="transfer", evidence_id="doc", evidence_scope="REFERENCE"):
    return {
        "schema": "phm.autogen.mechanism.v1",
        "id": "test-pump",
        "entities": [{"id": "pump", "label": "Pump", "kind": "pump"}],
        "channels": [
            {"id": "pressure", "label": "Pressure", "unit": "kPa", "hz": 10,
             "role": "sensor", "use": "input"},
            {"id": "command", "label": "Command", "unit": "0-1", "hz": 10,
             "role": "command", "use": "input"},
        ],
        "evidence": [
            {"id": "doc", "kind": "document", "source": "Reviewed spec",
             "scope": "REFERENCE", "note": "Documented pressure channel."},
            {"id": "hyp", "kind": "hypothesis", "source": "Assumption",
             "scope": "PROPOSED", "note": "Unverified dynamic response."},
        ],
        "relations": [
            {"id": "r-transfer", "kind": relation_kind, "inputs": ["command"],
             "outputs": ["pressure"], "evidence": [evidence_id],
             "condition": "nominal", "note": "declared relation"}
        ],
        "exclude_fields": ["fault", "asset_id"],
    }


def _call(graph, relation_ids=("r-transfer",), channel_ids=("pressure", "command"),
          role="TRAIN"):
    return match_graph_component(
        graph,
        default_component_registry().get("slow_dynamics_ssm"),
        requested_information_needs=("slow_dynamics", "long_memory"),
        selected_channel_ids=channel_ids,
        selected_relation_ids=relation_ids,
        data_role=role,
        split_digest="a" * 64,
        sample_count=512,
        task="classification",
        resource_limits={"max_parameters": 5000000, "max_latency_ms": 500},
    )


def test_graph_binding_emits_digest_bound_receipt():
    decision, receipt = _call(_graph())
    assert decision.eligible
    assert receipt["status"] == "ELIGIBLE"
    assert receipt["graph_digest_sha256"] == hashlib.sha256(
        json.dumps(_graph(), ensure_ascii=False, sort_keys=True,
                   separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()
    assert receipt["accepted_evidence_ids"] == ["doc"]
    assert receipt["training_performed"] is False
    assert receipt["production_approved"] is False
    assert len(receipt["receipt_digest_sha256"]) == 64


def test_hypothesis_on_relation_cannot_be_upgraded_by_unrelated_document():
    graph = _graph(evidence_id="hyp")
    # The unrelated documented edge must not promote the hypothesis-only edge.
    graph["relations"].append({
        "id": "r-unrelated", "kind": "measures", "inputs": ["pump"],
        "outputs": ["pressure"], "evidence": ["doc"],
        "condition": "nominal", "note": "unrelated measurement definition",
    })
    decision, receipt = _call(graph, relation_ids=("r-transfer", "r-unrelated"))
    assert not decision.eligible
    assert "REQUIRED_RELATION_MISSING" in decision.refusals
    assert receipt["accepted_evidence_ids"] == ["doc"]


def test_graph_binding_rejects_non_train_role():
    with pytest.raises(GraphBindingError, match="DESIGN_ROLE_MUST_BE_TRAIN"):
        _call(_graph(), role="FINAL")


def test_graph_binding_rejects_unknown_or_excluded_channel():
    graph = _graph()
    graph["channels"][0]["use"] = "exclude"
    with pytest.raises(GraphBindingError, match="CHANNEL_NOT_LEGAL_INPUT"):
        _call(graph)


def test_graph_binding_rejects_unknown_relation_endpoint():
    graph = _graph()
    graph["relations"][0]["outputs"] = ["missing-channel"]
    with pytest.raises(GraphBindingError, match="UNRESOLVED_RELATION_ENDPOINT"):
        _call(graph)


def test_graph_binding_rejects_unselected_channel_in_relation():
    graph = _graph()
    with pytest.raises(GraphBindingError, match="RELATION_USES_UNSELECTED_CHANNEL"):
        _call(graph, channel_ids=("pressure",))


def test_graph_binding_rejects_missing_evidence_reference():
    graph = _graph()
    graph["relations"][0]["evidence"] = ["missing-evidence"]
    with pytest.raises(GraphBindingError, match="UNRESOLVED_EVIDENCE"):
        _call(graph)


def test_graph_binding_rejects_unknown_schema_and_invalid_split_digest():
    graph = _graph()
    graph["schema"] = "phm.autogen.information-graph.v1"
    with pytest.raises(GraphBindingError, match="UNSUPPORTED_MECHANISM_GRAPH_SCHEMA"):
        _call(graph)
    graph = _graph()
    with pytest.raises(GraphBindingError, match="INVALID_SPLIT_DIGEST"):
        match_graph_component(
            graph, default_component_registry().get("slow_dynamics_ssm"),
            requested_information_needs=("slow_dynamics",),
            selected_channel_ids=("pressure", "command"),
            selected_relation_ids=("r-transfer",), data_role="TRAIN",
            split_digest="bad", sample_count=512, task="classification",
            resource_limits={"max_parameters": 5000000, "max_latency_ms": 500},
        )


def test_duplicate_graph_ids_are_rejected():
    graph = _graph()
    graph["channels"].append(dict(graph["channels"][0]))
    with pytest.raises(GraphBindingError, match="DUPLICATE_CHANNEL_ID"):
        _call(graph)



def test_graph_binding_rejects_cross_namespace_id_collision():
    graph = _graph()
    graph["entities"].append({"id": "pressure", "label": "Collision", "kind": "sensor"})
    with pytest.raises(GraphBindingError, match="CROSS_NAMESPACE_ID_COLLISION"):
        _call(graph)


def test_graph_binding_rejects_duplicate_selected_ids_and_string_needs():
    graph = _graph()
    with pytest.raises(GraphBindingError, match="DUPLICATE_SELECTED_CHANNEL_ID"):
        _call(graph, channel_ids=("pressure", "pressure"))
    with pytest.raises(GraphBindingError, match="INVALID_INFORMATION_NEEDS"):
        match_graph_component(
            graph, default_component_registry().get("slow_dynamics_ssm"),
            requested_information_needs="slow_dynamics",
            selected_channel_ids=("pressure", "command"),
            selected_relation_ids=("r-transfer",), data_role="TRAIN",
            split_digest="a" * 64, sample_count=512, task="classification",
            resource_limits={"max_parameters": 5000000, "max_latency_ms": 500},
        )
