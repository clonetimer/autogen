from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from phm_design.io import digest, read_json
from phm_design.mechanism import compile_case, csv_sample
from phm_design.mechanism_selection import common_selection, select_components


EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "mechanism"
LIMITS = dict(max_parameters=3_000_000, max_latency_ms=100)


@pytest.fixture
def loop():
    card = read_json(EXAMPLE / "card.json")
    return card, csv_sample(card, EXAMPLE / "series.csv", 128)


def _plan(card, sample, **kwargs):
    options = dict(task="classification", resource_limits=LIMITS, data_role="TRAIN")
    return select_components(card, sample, **{**options, **kwargs})


def _eligible(plan):
    return {c["component_id"] for c in plan["candidates"] if c["status"] == "ELIGIBLE"}


def _candidate(plan, component_id):
    return next(c for c in plan["candidates"] if c["component_id"] == component_id)


def test_real_v10_case_binds_graph_and_training_evidence(loop):
    plan = _plan(*loop)
    case = compile_case(*loop)
    assert plan["graph_sha256"] == case["graph.json"]["artifact_sha256"]
    assert plan["policy_sha256"] == case["policy.json"]["artifact_sha256"]
    assert plan["checks_sha256"] == case["checks.json"]["artifact_sha256"]
    assert plan["plan_sha256"] == digest({k: v for k, v in plan.items() if k != "plan_sha256"})
    assert _eligible(plan) == {"transient_tcn", "multiscale_temporal", "equipment_topology_gnn",
                               "differentiable_physics", "shared_group_encoder"}
    group = next(c for c in plan["candidates"] if c["component_id"] == "shared_group_encoder")
    assert group["channels"] == ["T_in", "backup"]
    assert [b["scope"] for b in group["bindings"]] == ["REFERENCE", "TRAIN_ONLY"]
    assert group["sample_count"] == 128
    assert all(c["sample_count"] == 126 for c in plan["candidates"] if c["need"] == "transient")
    assert all("wiring" not in c for c in plan["candidates"]
               if c["need"] in ("transient", "multi_scale", "redundancy"))
    gnn = _candidate(plan, "equipment_topology_gnn")
    assert gnn["wiring"] == {"owner": "exchanger", "nodes": gnn["channels"]}
    physics = _candidate(plan, "differentiable_physics")
    assert physics["sample_count"] == 60
    assert physics["wiring"] == dict(
        inputs=["T_in", "T_out"], output="delta", operation="temperature_span",
        when=[dict(channel="run", op="eq", value=1, unit="0–1")],
    )
    assert all("wiring" not in c for c in plan["candidates"] if c["status"] == "REFUSED")
    assert not plan["training_performed"] and not plan["production_approved"]


def test_reconstruction_blocks_alias_formula_and_hidden_predicate(loop):
    plan = _plan(*loop, task="reconstruction", target="T_in")
    assert plan["input_channels"] == ["T_out", "run"]
    assert all(set(c["channels"]) <= {"T_out", "run"} for c in plan["candidates"])
    run = _plan(*loop, task="reconstruction", target="run")
    assert "delta" not in run["input_channels"]
    assert all("e6" not in c["relation_ids"] for c in run["candidates"])
    for target in (None, "delta", "absent"):
        with pytest.raises(ValueError, match="TARGET_UNAVAILABLE"):
            _plan(*loop, task="reconstruction", target=target)


@pytest.mark.parametrize("entity_index", [0, 1])
def test_dictionary_membership_does_not_establish_physical_topology(loop, entity_index):
    from phm_design.mechanism_components import default_component_registry
    from phm_design.mechanism_graph_binding import match_graph_component

    card, sample = loop
    card["entities"][entity_index]["kind"] = "scope"
    plan = _plan(card, sample)
    gnn = next(c for c in plan["candidates"] if c["component_id"] == "equipment_topology_gnn")
    assert "LOGICAL_SCOPE" in gnn["refusals"]
    assert gnn["status"] == "REFUSED"
    assert "transient_tcn" in _eligible(plan)
    decision, _ = match_graph_component(
        card, default_component_registry().get("equipment_topology_gnn"),
        requested_information_needs=["equipment_topology"], selected_channel_ids=["T_in", "T_out"],
        selected_relation_ids=["e0", "e1", "e2"], data_role="TRAIN", split_digest=plan["train_sha256"],
        sample_count=128, task="classification", resource_limits=LIMITS,
    )
    assert not decision.eligible and "LOGICAL_SCOPE:e0" in decision.refusals


def test_training_prefix_frozen_against_held_out_mutations(loop):
    card, sample = loop
    expected = _plan(*loop)
    full = csv_sample(card, EXAMPLE / "series.csv", 160)
    full[2][128:, :] = 12345
    replay = (*full[:4], 128, sample[-1])
    assert _plan(card, replay, expected_train_sha256=expected["train_sha256"]) == expected
    full[2][0, 0] += 1
    with pytest.raises(ValueError, match="TRAIN_PREFIX_MISMATCH"):
        _plan(card, replay, expected_train_sha256=expected["train_sha256"])


def test_document_and_training_alias_must_refer_to_same_pair(loop):
    card, sample = loop
    alias = next(e for e in card["relations"] if e["kind"] == "alias")
    alias["inputs"] = ["T_out"]
    plan = _plan(card, sample)
    assert "shared_group_encoder" not in _eligible(plan)
    row = next(c for c in plan["candidates"] if c["component_id"] == "shared_group_encoder")
    assert "REQUIRED_EVIDENCE_MISSING" in row["refusals"]
    assert row["relation_ids"] == ["e7"]


def test_observed_residual_requires_aligned_support_on_its_formula(loop):
    card, sample = loop
    # The original zero residual cannot justify a residual branch.
    assert "physics_residual_learner" not in _eligible(_plan(card, sample))
    sample[2][:, 2] += 0.5
    assert "physics_residual_learner" not in _eligible(_plan(card, sample))  # 60 valid rows
    sample[2][:, 4] = 1
    plan = _plan(card, sample)
    row = next(c for c in plan["candidates"] if c["component_id"] == "physics_residual_learner")
    assert row["status"] == "ELIGIBLE" and row["sample_count"] == 128
    physics = _candidate(plan, "differentiable_physics")
    assert row["wiring"] == physics["wiring"] and row["relation_ids"] == physics["relation_ids"]
    assert row["bindings"][-1] == dict(relation_id="e6", scope="TRAIN_ONLY",
                                        evidence_ids=["checks.json"])


def test_reference_removal_changes_topology_without_changing_data(loop):
    torch = pytest.importorskip("torch")
    from phm_design.mechanism_network import build_classifier

    card, sample = loop
    initial = _plan(card, sample)
    card["relations"] = [e for e in card["relations"] if e["kind"] != "alias"]
    revised = _plan(card, sample)
    assert initial["train_sha256"] == revised["train_sha256"]
    assert initial["graph_sha256"] != revised["graph_sha256"]
    models = [build_classifier(p, classes=3) for p in (initial, revised)]
    names = [{b["component_id"] for b in m.topology["branches"]} for m in models]
    assert names[0] - names[1] == {"shared_group_encoder"}
    assert names[1] == {"transient_tcn", "multiscale_temporal",
                        "equipment_topology_gnn", "differentiable_physics"}
    assert all(m(torch.zeros(2, 16, 5)).shape == (2, 3) for m in models)


def test_proposed_control_and_mixed_evidence_do_not_enable_transition(loop):
    card, sample = loop
    edge = next(e for e in card["relations"] if e["kind"] == "control")
    edge["evidence"] = ["guess", "spec"]
    assert "conditional_state_transition" not in _eligible(_plan(card, sample))
    edge["evidence"] = ["spec"]
    plan = _plan(card, sample)
    assert "conditional_state_transition" in _eligible(plan)
    assert _candidate(plan, "conditional_state_transition")["wiring"] == {
        "commands": ["run"], "states": ["T_out"],
    }


def test_static_source_and_budget_checks_are_not_bypassed(loop):
    card, sample = loop
    card["relations"].append(dict(id="heat", kind="transfer", inputs=["T_in"], outputs=["T_out"],
                                  evidence=["spec"], condition="test", note="test", domain="thermal"))
    assert "slow_dynamics_ssm" in _eligible(_plan(card, sample))
    assert not _eligible(_plan(card, sample, resource_limits={}))
    with pytest.raises(ValueError, match="INVALID_RESOURCE"):
        _plan(card, sample, resource_limits={"max_parameters": np.inf})
    for role in ("VALIDATION", "FINAL"):
        with pytest.raises(ValueError, match="TRAIN"):
            _plan(card, sample, data_role=role)
    card["channels"][0]["use"] = "exclude"
    plan = _plan(card, sample)
    assert set(plan["input_channels"]) == {"T_out", "run"}
    assert all(set(c["channels"]) <= {"T_out", "run"} for c in plan["candidates"])


def test_gnn_requires_distinct_documented_measurements_on_the_same_child(loop):
    card, sample = loop
    measures = [e for e in card["relations"] if e["kind"] == "measures"]
    card["relations"].append(dict(measures[0], id="repeat"))
    for edge in measures[1:]:
        edge["inputs"] = ["plant"]
    assert "equipment_topology_gnn" not in _eligible(_plan(card, sample))
    measures[1]["inputs"] = ["exchanger"]
    measures[1]["evidence"] = ["spec", "guess"]
    assert "equipment_topology_gnn" not in _eligible(_plan(card, sample))
    measures[1]["evidence"] = ["spec"]
    row = _candidate(_plan(card, sample), "equipment_topology_gnn")
    assert row["wiring"] == dict(owner="exchanger", nodes=["T_in", "T_out"])
    assert row["sample_count"] == 128


@pytest.mark.parametrize("role", ["command", "status", "setpoint"])
def test_control_ports_follow_documented_roles_and_visible_channels(loop, role):
    card, sample = loop
    edge = next(e for e in card["relations"] if e["kind"] == "control")
    edge.update(evidence=["spec"], inputs=["T_in", "run"])
    card["channels"][-1]["role"] = role
    row = _candidate(_plan(card, sample), "conditional_state_transition")
    assert row["wiring"] == dict(commands=["run"], states=["T_in", "T_out"])
    card["channels"][-1]["use"] = "review"
    assert "conditional_state_transition" not in _eligible(_plan(card, sample))


@pytest.mark.parametrize("extra", [dict(lag_steps=2), dict(when=[
    dict(channel="run", op="eq", value=1, unit="0–1"),
])])
def test_control_requires_supported_synchronous_response(loop, extra):
    card, sample = loop
    edge = next(e for e in card["relations"] if e["kind"] == "control")
    edge.update(evidence=["spec"], **extra)
    row = _candidate(_plan(card, sample), "conditional_state_transition")
    assert "EXPLICIT_TEMPORAL_OR_CONDITION_ADAPTER_REQUIRED" in row["refusals"]
    assert row["status"] == "REFUSED" and "wiring" not in row


def test_physics_refuses_unconverted_units_repeated_derivations_and_weak_sources(loop):
    card, sample = loop
    formula = next(e for e in card["relations"] if e["kind"] == "derives")
    for i in (0, 1, 3):
        card["channels"][i]["unit"] = sample[1][i] = "degF"
    plan = _plan(card, sample)
    for name in ("differentiable_physics", "physics_residual_learner"):
        row = _candidate(plan, name)
        assert "EXPLICIT_UNIT_CONVERSION_REQUIRED" in row["refusals"]
        assert "wiring" not in row
    for i in (0, 1, 3):
        card["channels"][i]["unit"] = sample[1][i] = "degC"
    formula["evidence"] = ["spec", "guess"]
    assert "differentiable_physics" not in _eligible(_plan(card, sample))
    formula["evidence"] = ["spec"]
    card["relations"].append(dict(formula, id="repeat"))
    plan = _plan(card, sample)
    assert "delta" not in plan["input_channels"]
    assert "differentiable_physics" not in _eligible(plan)


@pytest.mark.parametrize("operation", ["difference", "sum"])
def test_two_input_physics_preserves_operand_order_and_repeated_condition_channel(loop, operation):
    card, sample = loop
    formula = next(e for e in card["relations"] if e["kind"] == "derives")
    for i in (0, 1, 2, 3):
        card["channels"][i]["unit"] = sample[1][i] = "kPa"
    formula.update(inputs=["T_out", "T_in"], formula={"op": operation},
                   when=[dict(channel="T_in", op="gt", value=0, unit="kPa")])
    row = _candidate(_plan(card, sample), "differentiable_physics")
    assert row["channels"] == ["T_out", "T_in", "delta"]
    assert row["wiring"] == dict(inputs=["T_out", "T_in"], output="delta",
                                 operation=operation, when=formula["when"])


@pytest.fixture
def groups(loop):
    card, sample = loop
    sample[2][:, 2] += 0.5
    sample[2][:, 4] = 1
    first = _plan(card, sample)
    sample[2][:32, 4] = 0
    sample[2][:, 3] *= -1
    return {"left": first, "right": _plan(card, sample)}


def _reseal(plan):
    plan["plan_sha256"] = digest({k: v for k, v in plan.items() if k != "plan_sha256"})


def test_common_selection_preserves_matching_edges_and_minimum_support(groups):
    plan = common_selection(groups)
    assert plan == common_selection(dict(reversed(groups.items())))
    assert plan["plan_sha256"] == digest({k: v for k, v in plan.items() if k != "plan_sha256"})
    assert plan["group_plan_sha256"] == {g: p["plan_sha256"] for g, p in groups.items()}
    assert plan["group_train_sha256"] == {g: p["train_sha256"] for g, p in groups.items()}
    assert "shared_group_encoder" in _eligible(groups["left"]) - _eligible(plan)
    assert all(c["status"] == "ELIGIBLE" for c in plan["candidates"])
    physical = _candidate(plan, "differentiable_physics")
    residual = _candidate(plan, "physics_residual_learner")
    assert physical["relation_ids"] == residual["relation_ids"] == ["left.e6", "right.e6"]
    assert {b["relation_id"] for b in residual["bindings"]} == set(physical["relation_ids"])
    assert physical["wiring"] == residual["wiring"]
    assert physical["sample_count"] == residual["sample_count"] == 96


def test_repeated_references_do_not_multiply_support_and_cannot_modify_source(groups):
    right = groups["right"]
    row = _candidate(right, "equipment_topology_gnn")
    right["candidates"].append(deepcopy(row))
    _reseal(right)
    combined = common_selection(groups)
    gnn, = [c for c in combined["candidates"] if c["component_id"] == "equipment_topology_gnn"]
    assert gnn["sample_count"] == 128
    gnn["wiring"]["nodes"].clear()
    assert row["wiring"]["nodes"] == row["channels"]


@pytest.mark.parametrize("field", ["wiring", "relation_ids"])
def test_common_selection_never_pairs_residual_to_other_formula(groups, field):
    right = groups["right"]
    row = _candidate(right, "physics_residual_learner")
    if field == "wiring":
        row["wiring"] = dict(row["wiring"], inputs=["T_out", "T_in"])
    else:
        row["relation_ids"] = ["other"]
    _reseal(right)
    plan = common_selection(groups)
    assert "physics_residual_learner" not in _eligible(plan)
    assert "differentiable_physics" in _eligible(plan)


@pytest.mark.parametrize("field", ["card_sha256", "train_sha256", "data_role", "task",
                                  "input_channels", "resource_limits", "plan_sha256"])
def test_common_selection_rejects_wrong_split_duplicate_source_or_incompatible_plans(groups, field):
    right = groups["right"]
    right[field] = dict(
        card_sha256="a" * 64, train_sha256=groups["left"]["train_sha256"],
        data_role="FINAL", task="reconstruction", input_channels=right["input_channels"][::-1],
        resource_limits=dict(LIMITS, max_latency_ms=150), plan_sha256="b" * 64,
    )[field]
    if field != "plan_sha256":
        _reseal(right)
    with pytest.raises(ValueError, match="GROUP"):
        common_selection(groups)


def test_common_selection_empty_intersection_does_not_fall_back(groups):
    with pytest.raises(ValueError, match="GROUP"):
        common_selection({"left": groups["left"]})
    right = groups["right"]
    right["candidates"] = []
    _reseal(right)
    plan = common_selection(groups)
    assert plan["candidates"] == []
    pytest.importorskip("torch")
    from phm_design.mechanism_network import build_classifier
    with pytest.raises(ValueError, match="NO_SUPPORTED"):
        build_classifier(plan, classes=2)
