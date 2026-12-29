import hashlib
import json
from pathlib import Path

import pytest

from phm_design.mechanism import build
from phm_design.mechanism_components import default_component_registry
from phm_design.mechanism_graph_binding import GraphBindingError, match_graph_component


def _graph(relation_kind="transfer", evidence_id="doc"):
    return {
        "schema": "phm.autogen.mechanism.v1",
        "id": "test-pump",
        "title": "Pump response",
        "context": "Synthetic pressure and command channels.",
        "split": "First 512 samples for design.",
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
            {"id": "obs", "kind": "observation", "source": "Full record",
             "scope": "RETROSPECTIVE", "note": "Post-hoc review only."},
        ],
        "relations": [
            {"id": "r-transfer", "kind": relation_kind, "inputs": ["command"],
             "outputs": ["pressure"], "evidence": [evidence_id],
             "condition": "nominal", "note": "declared relation"}
        ],
        "exclude_fields": ["fault", "asset_id"],
    }


def _call(graph, relation_ids=("r-transfer",), channel_ids=("pressure", "command"),
          role="TRAIN", component="slow_dynamics_ssm", needs=("slow_dynamics", "long_memory")):
    return match_graph_component(
        graph,
        default_component_registry().get(component),
        requested_information_needs=needs,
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
    assert receipt["compiled_graph_sha256"] == build(_graph())["artifact_sha256"]
    assert receipt["relation_bindings"] == [{
        "relation_id": "r-transfer", "kind": "transfer",
        "scope": "REFERENCE", "status": "documented", "logical_scope": False,
        "evidence_ids": ["doc"], "accepted_evidence_ids": ["doc"],
    }]
    assert receipt["accepted_evidence_ids"] == ["doc"]
    assert receipt["training_performed"] is False
    assert receipt["production_approved"] is False
    expected = receipt.pop("receipt_digest_sha256")
    assert expected == hashlib.sha256(
        json.dumps(receipt, ensure_ascii=False, sort_keys=True,
                   separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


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
    assert decision.missing_evidence == ("document",)
    assert receipt["accepted_evidence_ids"] == ["doc"]
    assert [e["accepted_evidence_ids"] for e in receipt["relation_bindings"]] == [[], ["doc"]]


@pytest.mark.parametrize(("other", "scope"), [("hyp", "PROPOSED"), ("obs", "RETROSPECTIVE")])
def test_mixed_evidence_is_refused_as_a_whole_edge(other, scope):
    graph = _graph()
    graph["relations"][0]["evidence"].append(other)
    decision, receipt = _call(graph)
    assert not decision.eligible
    assert receipt["accepted_evidence_ids"] == []
    binding, = receipt["relation_bindings"]
    assert binding["scope"] == scope
    assert binding["evidence_ids"] == ["doc", other]
    assert binding["accepted_evidence_ids"] == []


def test_documented_transfer_cannot_cover_an_unreviewed_second_transfer():
    graph = _graph()
    graph["relations"].append(dict(graph["relations"][0], id="r-other", evidence=["hyp"]))
    decision, receipt = _call(graph, relation_ids=("r-transfer", "r-other"))
    assert not decision.eligible and decision.score == 0
    assert "RELATION_NOT_REFERENCE:r-other" in decision.refusals
    assert receipt["status"] == "REFUSED"
    assert receipt == _call(graph, relation_ids=("r-other", "r-transfer"))[1]


@pytest.mark.parametrize("selected", [True, False])
def test_forged_reference_observation_invalidates_the_entire_card(selected):
    graph = _graph(evidence_id="obs" if selected else "doc")
    graph["evidence"][-1]["scope"] = "REFERENCE"
    with pytest.raises(GraphBindingError, match="MECHANISM_EVIDENCE_SCOPE"):
        _call(graph)


def test_v10_full_card_validation_runs_after_specific_selection_errors():
    graph = _graph(evidence_id="missing")
    del graph["title"]
    with pytest.raises(GraphBindingError, match="UNRESOLVED_EVIDENCE"):
        _call(graph)
    graph["relations"][0]["evidence"] = ["doc"]
    with pytest.raises(GraphBindingError, match="COMPOSITION_REQUIRED.*title"):
        _call(graph)


def test_reference_documents_do_not_satisfy_train_observation_requirements():
    decision, _ = _call(_graph(), component="transient_tcn", needs=("transient",))
    assert not decision.eligible
    assert decision.missing_evidence == ("observation",)


def test_retrospective_association_cannot_supply_training_observations():
    graph = _graph(relation_kind="association", evidence_id="obs")
    decision, receipt = _call(graph, component="transient_tcn", needs=("transient",))
    assert not decision.eligible
    assert decision.missing_evidence == ("observation",)
    assert receipt["relation_bindings"][0]["scope"] == "RETROSPECTIVE"
    assert receipt["accepted_evidence_ids"] == []


def test_training_evidence_cannot_be_declared_in_a_knowledge_card():
    graph = _graph(relation_kind="association", evidence_id="obs")
    graph["evidence"][-1]["scope"] = "TRAIN_ONLY"
    with pytest.raises(GraphBindingError, match="INVALID_MECHANISM_CARD:.*scope"):
        _call(graph)


def test_v10_heat_card_requires_the_condition_channel_on_the_formula_edge():
    path = Path(__file__).resolve().parents[2] / "examples/mechanism/card.json"
    graph = json.loads(path.read_text(encoding="utf-8"))
    channels = ("T_in", "T_out", "delta")
    options = dict(relation_ids=("e6",), component="differentiable_physics",
                   needs=("numeric_derivation",))
    with pytest.raises(GraphBindingError, match="RELATION_USES_UNSELECTED_CHANNEL:e6"):
        _call(graph, channel_ids=channels, **options)
    decision, receipt = _call(graph, channel_ids=channels + ("run",), **options)
    assert decision.eligible
    assert receipt["accepted_evidence_ids"] == ["spec"]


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
    with pytest.raises(GraphBindingError, match="INVALID_SELECTED_CHANNEL_ID"):
        _call(graph, channel_ids="pressure")
    with pytest.raises(GraphBindingError, match="INVALID_SELECTED_RELATION_ID"):
        _call(graph, relation_ids=(["r-transfer"],))
    with pytest.raises(GraphBindingError, match="INVALID_INFORMATION_NEEDS"):
        match_graph_component(
            graph, default_component_registry().get("slow_dynamics_ssm"),
            requested_information_needs="slow_dynamics",
            selected_channel_ids=("pressure", "command"),
            selected_relation_ids=("r-transfer",), data_role="TRAIN",
            split_digest="a" * 64, sample_count=512, task="classification",
            resource_limits={"max_parameters": 5000000, "max_latency_ms": 500},
        )
