from phm_design.mechanism_component import (
    ComponentSpec, ContractError, compile_topology, match_component,
)
from phm_design.mechanism_components import default_component_registry


def test_default_catalog_has_eight_distinct_candidates():
    registry = default_component_registry()
    assert len(registry.list()) == 8
    assert len({item.component_id for item in registry.list()}) == 8


def test_topology_gnn_requires_documented_device_topology():
    spec = default_component_registry().get("equipment_topology_gnn")
    decision = match_component(
        spec, information_needs={"equipment_topology", "spatial_dependency"},
        relation_kinds={"contains", "measures"}, evidence_kinds={"document"},
        task="localization", channel_count=12, sample_count=500,
        resource_limits={"max_parameters": 5000000, "max_latency_ms": 500},
    )
    assert decision.eligible and decision.score == 1.0


def test_statistical_association_cannot_substitute_for_physical_topology():
    spec = default_component_registry().get("equipment_topology_gnn")
    decision = match_component(
        spec, information_needs={"equipment_topology"}, relation_kinds={"association"},
        evidence_kinds={"observation"}, task="localization", channel_count=12,
        sample_count=500,
        resource_limits={"max_parameters": 5000000, "max_latency_ms": 500},
    )
    assert not decision.eligible
    assert "REQUIRED_RELATION_MISSING" in decision.refusals
    assert "REQUIRED_EVIDENCE_MISSING" in decision.refusals


def test_slow_dynamics_requires_enough_samples():
    spec = default_component_registry().get("slow_dynamics_ssm")
    decision = match_component(
        spec, information_needs={"slow_dynamics", "long_memory"},
        relation_kinds={"transfer"}, evidence_kinds={"document"},
        task="classification", channel_count=4, sample_count=64,
        resource_limits={"max_parameters": 5000000, "max_latency_ms": 500},
    )
    assert not decision.eligible
    assert "INSUFFICIENT_SAMPLES" in decision.refusals


def test_resource_overrun_fails_closed():
    spec = default_component_registry().get("transient_tcn")
    decision = match_component(
        spec, information_needs={"transient"}, relation_kinds=set(),
        evidence_kinds={"observation"}, task="classification", channel_count=4,
        sample_count=100, resource_limits={"max_latency_ms": 10},
    )
    assert not decision.eligible
    assert "RESOURCE_LIMIT_EXCEEDED:max_latency_ms" in decision.refusals


def test_missing_resource_budget_fails_closed():
    spec = default_component_registry().get("transient_tcn")
    decision = match_component(
        spec, information_needs={"transient"}, relation_kinds=set(),
        evidence_kinds={"observation"}, task="classification", channel_count=4,
        sample_count=100,
    )
    assert not decision.eligible
    assert "RESOURCE_BUDGET_UNDECLARED:max_parameters" in decision.refusals
    assert "RESOURCE_BUDGET_UNDECLARED:max_latency_ms" in decision.refusals


def _eligible_transient():
    return match_component(
        default_component_registry().get("transient_tcn"),
        information_needs={"transient"}, relation_kinds=set(),
        evidence_kinds={"observation"}, task="classification", channel_count=4,
        sample_count=100,
        resource_limits={"max_parameters": 5000000, "max_latency_ms": 500},
    )


def test_topology_compiler_is_deterministic_and_does_not_train():
    residual = match_component(
        default_component_registry().get("physics_residual_learner"),
        information_needs={"residual_learning"}, relation_kinds={"derives"},
        evidence_kinds={"document", "observation"}, task="classification",
        channel_count=4, sample_count=100,
        resource_limits={"max_parameters": 5000000, "max_latency_ms": 500},
    )
    topology = compile_topology(
        [_eligible_transient(), residual],
        {"physics_residual_learner": ["transient_tcn"]},
    )
    assert topology["components"] == ["transient_tcn", "physics_residual_learner"]
    assert topology["training_performed"] is False
    assert topology["production_approved"] is False


def test_topology_compiler_rejects_unknown_dependencies_and_cycles():
    decision = _eligible_transient()
    try:
        compile_topology([decision], {"transient_tcn": ["missing"]})
    except ContractError as exc:
        assert "DEPENDENCY_NOT_SELECTED" in str(exc)
    else:
        raise AssertionError("unknown dependency accepted")

    other = match_component(
        default_component_registry().get("multiscale_temporal"),
        information_needs={"multi_scale"}, relation_kinds=set(),
        evidence_kinds={"observation"}, task="classification", channel_count=4,
        sample_count=100,
        resource_limits={"max_parameters": 5000000, "max_latency_ms": 500},
    )
    try:
        compile_topology(
            [decision, other],
            {"transient_tcn": ["multiscale_temporal"],
             "multiscale_temporal": ["transient_tcn"]},
        )
    except ContractError as exc:
        assert "TOPOLOGY_CYCLE" in str(exc)
    else:
        raise AssertionError("cycle accepted")



def test_topology_compiler_rejects_unselected_dependency_sources():
    decision = _eligible_transient()
    try:
        compile_topology(
            [decision],
            {"not_selected": ["transient_tcn"]},
        )
    except ContractError as exc:
        assert "DEPENDENCY_SOURCE_NOT_SELECTED" in str(exc)
    else:
        raise AssertionError("unselected dependency source accepted")


def test_topology_compiler_rejects_duplicate_and_self_dependencies():
    decision = _eligible_transient()
    for dependencies, expected in (
        ({"transient_tcn": ["transient_tcn"]}, "SELF_DEPENDENCY"),
        ({"transient_tcn": ["missing", "missing"]}, "DUPLICATE_DEPENDENCY"),
    ):
        try:
            compile_topology([decision], dependencies)
        except ContractError as exc:
            assert expected in str(exc)
        else:
            raise AssertionError(f"{expected} accepted")


def test_topology_compiler_rejects_duplicate_component_decisions():
    decision = _eligible_transient()
    try:
        compile_topology([decision, decision], {})
    except ContractError as exc:
        assert "DUPLICATE_COMPONENT_DECISION" in str(exc)
    else:
        raise AssertionError("duplicate component decision accepted")


def test_component_cost_rejects_boolean_and_nonfinite_values():
    import math
    raw = {
        "component_id": "bad_cost", "capabilities": ["x"], "required_relations": [],
        "supported_tasks": ["classification"], "min_channels": 1, "max_channels": 4,
        "evidence_required": [], "applicable_conditions": {}, "input_contract": {},
        "output_contract": {}, "limitations": [], "cost": {"max_latency_ms": True},
    }
    for value in (True, float("nan"), float("inf"), -1.0):
        raw["cost"] = {"max_latency_ms": value}
        try:
            ComponentSpec.from_dict(raw)
        except ContractError as exc:
            assert "cost" in str(exc)
        else:
            raise AssertionError(f"invalid cost accepted: {value!r}")


def test_component_contract_rejects_invalid_channel_bounds():
    raw = {
        "component_id": "bad", "capabilities": ["x"], "required_relations": [],
        "supported_tasks": ["classification"], "min_channels": 4, "max_channels": 2,
        "evidence_required": [], "applicable_conditions": {}, "input_contract": {},
        "output_contract": {}, "limitations": [], "cost": {},
    }
    try:
        ComponentSpec.from_dict(raw)
    except ContractError as exc:
        assert "channel bounds" in str(exc)
    else:
        raise AssertionError("invalid channel bounds accepted")
