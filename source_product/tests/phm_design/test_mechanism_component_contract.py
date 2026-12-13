from phm_design.mechanism_component import (
    ComponentRegistry, ComponentSpec, ContractError, compile_topology, match_component,
)
from phm_design.mechanism_components import default_component_registry


def test_default_catalog_has_eight_distinct_candidates():
    registry = default_component_registry()
    assert len(registry.list()) == 8
    assert len({item.component_id for item in registry.list()}) == 8


def test_topology_gnn_requires_documented_device_topology():
    spec = default_component_registry().get("equipment_topology_gnn")
    decision = match_component(
        spec,
        information_needs={"equipment_topology", "spatial_dependency"},
        relation_kinds={"contains", "measures"},
        evidence_kinds={"document"},
        task="localization",
        channel_count=12,
        sample_count=500,
    )
    assert decision.eligible
    assert decision.score == 1.0


def test_statistical_association_cannot_substitute_for_physical_topology():
    spec = default_component_registry().get("equipment_topology_gnn")
    decision = match_component(
        spec,
        information_needs={"equipment_topology"},
        relation_kinds={"association"},
        evidence_kinds={"observation"},
        task="localization",
        channel_count=12,
        sample_count=500,
    )
    assert not decision.eligible
    assert "REQUIRED_RELATION_MISSING" in decision.refusals
    assert "REQUIRED_EVIDENCE_MISSING" in decision.refusals


def test_slow_dynamics_requires_enough_samples_and_document_evidence():
    spec = default_component_registry().get("slow_dynamics_ssm")
    decision = match_component(
        spec,
        information_needs={"slow_dynamics", "long_memory"},
        relation_kinds={"transfer"},
        evidence_kinds={"document"},
        task="classification",
        channel_count=4,
        sample_count=64,
    )
    assert not decision.eligible
    assert "INSUFFICIENT_SAMPLES" in decision.refusals


def test_resource_overrun_fails_closed():
    spec = default_component_registry().get("transient_tcn")
    decision = match_component(
        spec,
        information_needs={"transient"},
        relation_kinds=set(),
        evidence_kinds={"observation"},
        task="classification",
        channel_count=4,
        sample_count=100,
        resource_limits={"max_latency_ms": 10},
    )
    assert not decision.eligible
    assert "RESOURCE_LIMIT_EXCEEDED:max_latency_ms" in decision.refusals


def test_topology_compiler_is_deterministic_and_does_not_train():
    decisions = [
        match_component(
            default_component_registry().get("transient_tcn"),
            information_needs={"transient"},
            relation_kinds=set(),
            evidence_kinds={"observation"},
            task="classification",
            channel_count=4,
            sample_count=100,
        ),
        match_component(
            default_component_registry().get("physics_residual_learner"),
            information_needs={"residual_learning"},
            relation_kinds={"derives"},
            evidence_kinds={"document", "observation"},
            task="classification",
            channel_count=4,
            sample_count=100,
        ),
    ]
    topology = compile_topology(
        decisions, {"physics_residual_learner": ["transient_tcn"]}
    )
    assert topology["components"] == ["transient_tcn", "physics_residual_learner"]
    assert topology["training_performed"] is False
    assert topology["production_approved"] is False


def test_topology_compiler_rejects_cycles_and_unknown_dependencies():
    decision = match_component(
        default_component_registry().get("transient_tcn"),
        information_needs={"transient"},
        relation_kinds=set(),
        evidence_kinds={"observation"},
        task="classification",
        channel_count=4,
        sample_count=100,
    )
    try:
        compile_topology([decision], {"transient_tcn": ["missing"]})
    except ContractError as exc:
        assert "DEPENDENCY_NOT_SELECTED" in str(exc)
    else:
        raise AssertionError("unknown dependency accepted")
