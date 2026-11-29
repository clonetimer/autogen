import copy
import hashlib
import json

import pytest

from phm_design.industrial_contracts.aas_mechanism_bridge import (
    MechanismBridgeRejected,
    compile_aas_mechanism_hints,
    validate_aas_document_hypotheses,
)


def digest(value):
    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"),
        ensure_ascii=False, allow_nan=False,
    ).encode("utf-8")).hexdigest()


def valid_result():
    text = "输入 torque_cmd 变化后，wheel_speed 响应存在动态滞后。"
    span = {
        "id": "S1",
        "source_type": "bm25_verbatim_window",
        "start": 0,
        "end": len(text),
        "text": text,
        "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "score": 1.25,
        "paragraph": 2,
        "context_paragraphs": [1, 3],
    }
    candidate = {
        "id": "H1",
        "family": "lagged_response",
        "driver": {"id": "C1", "name": "torque_cmd", "unit": "N m"},
        "response": {"id": "C2", "name": "wheel_speed", "unit": "rpm"},
        "support_status": "HYPOTHESIS_ONLY",
        "scope": "lagged",
        "evidence": [copy.deepcopy(span)],
        "contradictions": [],
        "assumption_codes": ["time_history"],
        "signal_codes": ["lag_response"],
        "simulator_contract": {
            "adapter": "NEW_SOLVER_ADAPTER_REQUIRED",
            "outputs": ["lag_response"],
            "inputs": ["time_history", "sampling_interval", "lagged_input_output_pairs"],
            "assumptions": ["time_history"],
            "requires_operator_model_review": True,
            "requires_simulation_bank": True,
            "ready_for_isgn": False,
        },
        "proposal_is_evidence": False,
        "execution_authorized": False,
    }
    candidates = [candidate]
    evidence = [{
        key: span[key] for key in ("id", "start", "end", "sha256")
    }]
    result = {
        "schema": "AAS-DOCUMENT-HYPOTHESIS-EXPANSION/1",
        "status": "REVIEW_REQUIRED",
        "provider": "ollama",
        "model": "qwen2.5:1.5b",
        "model_identity": "sha256:" + "a" * 64,
        "document_sha256": "b" * 64,
        "scope_sha256": "c" * 64,
        "input_sha256": "d" * 64,
        "prompt_sha256": "e" * 64,
        "source_evidence": [span],
        "scope_clause_refs": [],
        "retrieval": {"used_windows": 1, "omitted_windows": 0},
        "candidates": candidates,
        "questions": [],
        "allowed_families": ["lagged_response", "unknown"],
        "document_bytes": len(text.encode("utf-8")),
        "context_bytes": len(text.encode("utf-8")),
        "context_reduction_bytes": 0,
        "context_reduction_percent": 0.0,
        "prompt_bytes": 500,
        "schema_bytes": 900,
        "full_schema_bytes": 1200,
        "schema_reduction_percent": 25.0,
        "scope_clause_count": 0,
        "scope_review_required": False,
        "all_scope_clauses_included": True,
        "complete_document_coverage": False,
        "complete_scope_verified": False,
        "usage": {"input_tokens": 100, "output_tokens": 40},
        "current_usage": {"input_tokens": 100, "output_tokens": 40},
        "generation_calls": 1,
        "cache_hit": False,
        "max_output_tokens": 512,
        "proposal_is_evidence": False,
        "semantic_truth_verified": False,
        "execution_authorized": False,
        "requires_operator_review": True,
    }
    receipt_body = {
        "schema": "AAS-DOCUMENT-HYPOTHESIS-RECEIPT/1",
        "document_sha256": result["document_sha256"],
        "scope_sha256": result["scope_sha256"],
        "input_sha256": result["input_sha256"],
        "evidence": evidence,
        "hypotheses_sha256": digest(candidates),
    }
    result["receipt_sha256"] = digest(receipt_body)
    return result


def valid_pipeline_study():
    body = {
        "schema": "phm.autogen.pipeline-design.v1",
        "candidate_count": 2,
        "pipeline_designs": [
            {"algorithm_family": "linear"},
            {"algorithm_family": "random_forest"},
        ],
        "folds": [],
        "validation_calibration_final_used": False,
        "preprocessing_selection_uses_labels": False,
        "scope": "SOURCE_TRAIN_INTERNAL_RESEARCH_ONLY",
    }
    return {**body, "study_sha256": digest(body)}


def test_compiles_aas_hypotheses_to_review_only_data_requirements():
    result = valid_result()
    hints = compile_aas_mechanism_hints(result)
    assert hints["status"] == "OPERATOR_REVIEW_REQUIRED"
    assert hints["candidate_hints"][0]["feature_code"] == "lag_response"
    assert "uniform_sampling_interval" in hints["candidate_hints"][0]["feature_requirements"]
    assert "sampling_interval" in hints["candidate_hints"][0]["data_requirements"]
    assert hints["candidate_hints"][0]["dor_execution"].startswith("BLOCKED")
    assert hints["additional_llm_calls"] == 0
    assert hints["additional_llm_tokens"] == 0
    assert hints["execution_authorized"] is False
    assert hints["pipeline_policy"]["hypotheses_are_training_labels"] is False
    assert hints["pipeline_policy"]["model_family_filter_applied"] is False


def test_attaches_pipeline_study_without_changing_algorithm_families():
    study = valid_pipeline_study()
    hints = compile_aas_mechanism_hints(valid_result(), study)
    assert hints["pipeline_policy"]["candidate_families"] == ["linear", "random_forest"]
    assert hints["pipeline_policy"]["candidate_families_unchanged"] is True
    assert hints["pipeline_study"]["study_sha256"] == study["study_sha256"]


def test_tampered_source_span_or_receipt_is_rejected():
    result = valid_result()
    result["source_evidence"][0]["text"] += "tampered"
    with pytest.raises(MechanismBridgeRejected):
        validate_aas_document_hypotheses(result)

    result = valid_result()
    result["receipt_sha256"] = "f" * 64
    with pytest.raises(MechanismBridgeRejected):
        validate_aas_document_hypotheses(result)


def test_counter_hypothesis_is_preserved_but_not_promoted():
    result = valid_result()
    candidate = result["candidates"][0]
    candidate["support_status"] = "CONTRADICTED"
    candidate["contradictions"] = [copy.deepcopy(result["source_evidence"][0])]
    receipt_body = {
        "schema": "AAS-DOCUMENT-HYPOTHESIS-RECEIPT/1",
        "document_sha256": result["document_sha256"],
        "scope_sha256": result["scope_sha256"],
        "input_sha256": result["input_sha256"],
        "evidence": [{
            key: result["source_evidence"][0][key]
            for key in ("id", "start", "end", "sha256")
        }],
        "hypotheses_sha256": digest(result["candidates"]),
    }
    result["receipt_sha256"] = digest(receipt_body)
    hints = compile_aas_mechanism_hints(result)
    assert hints["candidate_hints"][0]["recommended_action"] == "RETAIN_AS_COUNTER_HYPOTHESIS"


def test_mutated_pipeline_study_is_rejected():
    study = valid_pipeline_study()
    study["pipeline_designs"][0]["algorithm_family"] = "tree"
    with pytest.raises(MechanismBridgeRejected):
        compile_aas_mechanism_hints(valid_result(), study)
