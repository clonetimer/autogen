from pathlib import Path

import numpy as np
import pytest

from phm_design.io import digest, read_json
from phm_design.mechanism import compile_case, csv_sample
from phm_design.mechanism_selection import select_components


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
    assert names[1] == {"transient_tcn", "multiscale_temporal"}
    assert all(m(torch.zeros(2, 16, 5)).shape == (2, 3) for m in models)


def test_proposed_control_and_mixed_evidence_do_not_enable_transition(loop):
    card, sample = loop
    edge = next(e for e in card["relations"] if e["kind"] == "control")
    edge["evidence"] = ["guess", "spec"]
    assert "conditional_state_transition" not in _eligible(_plan(card, sample))
    edge["evidence"] = ["spec"]
    assert "conditional_state_transition" in _eligible(_plan(card, sample))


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
