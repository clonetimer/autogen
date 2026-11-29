"""Validate AAS P1-C mechanism receipts for downstream AutoGen planning.

This is a deterministic contract bridge, not another agent. It preserves the
AAS evidence receipt, translates mechanism hypotheses into explicit feature
and data requirements, and deliberately does not map physics families to ML
algorithm families or authorize execution.
"""
from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
import re

from .contracts import ContractRejected


SCHEMA = "phm.autogen.aas-mechanism-hints.v1"
AAS_SCHEMA = "AAS-DOCUMENT-HYPOTHESIS-EXPANSION/1"
RECEIPT_SCHEMA = "AAS-DOCUMENT-HYPOTHESIS-RECEIPT/1"
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_SCOPE = frozenset({"all", "conditional", "lagged", "unknown"})
_SUPPORT = frozenset({"TEXT_SUPPORTED", "HYPOTHESIS_ONLY", "CONTRADICTED"})

# These are physical/data requirements, not ML model-family recommendations.
FAMILY_POLICY = {
    "tracking_difference": {
        "adapter": "EXISTING_AAS_RELATION_FAMILY",
        "inputs": ["time_aligned_command_measurement", "same_engineering_unit"],
        "assumptions": ["normal_only", "same_time"],
        "outputs": ["tracking_error"],
        "feature_requirements": ["time_aligned_command_measurement", "same_engineering_unit"],
        "data_requirements": ["command_channel", "measurement_channel", "shared_timebase"],
        "solver_owner": "AAS",
        "solver_status": "AAS_ADVISORY_RELATION_ONLY",
    },
    "affine_response": {
        "adapter": "EXISTING_AAS_RELATION_FAMILY",
        "inputs": ["normal_input_output_pairs", "input_range"],
        "assumptions": ["normal_only", "linear_range"],
        "outputs": ["linear_residual"],
        "feature_requirements": ["normal_input_output_pairs", "declared_linear_range"],
        "data_requirements": ["input_channel", "response_channel", "normal_training_records"],
        "solver_owner": "AAS",
        "solver_status": "AAS_ADVISORY_RELATION_ONLY",
    },
    "lagged_response": {
        "adapter": "NEW_SOLVER_ADAPTER_REQUIRED",
        "inputs": ["time_history", "sampling_interval", "lagged_input_output_pairs"],
        "assumptions": ["time_history"],
        "outputs": ["lag_response"],
        "feature_requirements": ["lagged_input_output_pairs", "uniform_sampling_interval"],
        "data_requirements": ["input_channel", "response_channel", "time_history", "sampling_interval"],
        "solver_owner": "AAS",
        "solver_status": "NEW_FORWARD_SOLVER_REVIEW_REQUIRED",
    },
    "saturation": {
        "adapter": "STATIC_TWO_SIDED_SATURATION_CLIP/1",
        "inputs": ["monotonic_input_output_sweeps", "lower_and_upper_plateau_coverage", "linear_interior"],
        "assumptions": ["input_range"],
        "outputs": ["saturation_plateau"],
        "feature_requirements": ["monotonic_input_output_sweeps", "lower_and_upper_plateau_coverage", "linear_interior"],
        "data_requirements": ["input_channel", "response_channel", "sweep_direction", "lower_and_upper_plateau_records"],
        "solver_owner": "AAS",
        "solver_status": "STATIC_TWO_SIDED_SCOPE_ONLY_REQUIRES_REVIEW",
    },
    "hysteresis": {
        "adapter": "NEW_SOLVER_ADAPTER_REQUIRED",
        "inputs": ["up_down_sweep_history", "direction_of_travel"],
        "assumptions": ["sweep_history"],
        "outputs": ["directional_hysteresis"],
        "feature_requirements": ["up_down_sweep_history", "direction_of_travel"],
        "data_requirements": ["input_channel", "response_channel", "up_sweep", "down_sweep"],
        "solver_owner": "DOMAIN_EXPERT",
        "solver_status": "NEW_FORWARD_SOLVER_REQUIRED",
    },
    "context_dependent": {
        "adapter": "NEW_SOLVER_ADAPTER_REQUIRED",
        "inputs": ["context_labels", "stratified_normal_replay"],
        "assumptions": ["context_stratification"],
        "outputs": ["context_shift"],
        "feature_requirements": ["context_stratification", "within_context_normal_replay"],
        "data_requirements": ["context_labels", "input_channel", "response_channel"],
        "solver_owner": "DOMAIN_EXPERT",
        "solver_status": "NEW_FORWARD_SOLVER_REQUIRED",
    },
    "unknown": {
        "adapter": "DOMAIN_EXPERT_MODEL_FORM_REQUIRED",
        "inputs": ["operator_defined_observables"],
        "assumptions": ["unknown"],
        "outputs": ["unknown"],
        "feature_requirements": ["operator_defined_observables"],
        "data_requirements": ["operator_defined_observables", "expert_model_definition"],
        "solver_owner": "DOMAIN_EXPERT",
        "solver_status": "EXPERT_FORMALIZATION_REQUIRED",
    },
}


class MechanismBridgeRejected(ContractRejected):
    """AAS mechanism evidence is malformed, unbound or unsafe for planning."""


def _reject(reason):
    raise MechanismBridgeRejected(reason)


def _canonical(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"),
        ensure_ascii=False, allow_nan=False,
    )


def _digest(value):
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _is_sha(value):
    return isinstance(value, str) and _HEX64.fullmatch(value) is not None


def _validate_span(span, source_id=None):
    if not isinstance(span, Mapping):
        _reject("P1C_AAS_EVIDENCE_SPAN_NOT_MAPPING")
    required = {"id", "start", "end", "text", "sha256"}
    if not required.issubset(span):
        _reject("P1C_AAS_EVIDENCE_SPAN_FIELDS_MISSING")
    sid, start, end, text, digest = (
        span["id"], span["start"], span["end"], span["text"], span["sha256"]
    )
    if (
        type(sid) is not str
        or not re.fullmatch(r"S[1-9][0-9]*", sid)
        or (source_id is not None and sid != source_id)
        or type(start) is not int
        or type(end) is not int
        or start < 0
        or end <= start
        or type(text) is not str
        or not text
        or end - start != len(text)
        or not _is_sha(digest)
        or hashlib.sha256(text.encode("utf-8")).hexdigest() != digest
    ):
        _reject("P1C_AAS_EVIDENCE_SPAN_HASH_OR_OFFSET_MISMATCH")
    return sid


def _validate_pipeline_study(study):
    if not isinstance(study, Mapping):
        _reject("P1C_AUTOGEN_PIPELINE_STUDY_NOT_MAPPING")
    if study.get("schema") != "phm.autogen.pipeline-design.v1":
        _reject("P1C_AUTOGEN_PIPELINE_STUDY_SCHEMA_MISMATCH")
    digest = study.get("study_sha256")
    if not _is_sha(digest):
        _reject("P1C_AUTOGEN_PIPELINE_STUDY_DIGEST_MISSING")
    body = {key: value for key, value in study.items() if key != "study_sha256"}
    if _digest(body) != digest:
        _reject("P1C_AUTOGEN_PIPELINE_STUDY_MUTATED")
    if (
        study.get("scope") != "SOURCE_TRAIN_INTERNAL_RESEARCH_ONLY"
        or study.get("validation_calibration_final_used") is not False
        or study.get("preprocessing_selection_uses_labels") is not False
    ):
        _reject("P1C_AUTOGEN_PIPELINE_STUDY_SOURCE_ROLE_POLICY_MISMATCH")
    designs = study.get("pipeline_designs")
    if (
        not isinstance(designs, list)
        or len(designs) != study.get("candidate_count")
        or any(not isinstance(row, Mapping) or type(row.get("algorithm_family")) is not str
               for row in designs)
    ):
        _reject("P1C_AUTOGEN_PIPELINE_DESIGN_LIST_INVALID")
    families = []
    for row in designs:
        family = row["algorithm_family"]
        if family not in families:
            families.append(family)
    return {
        "study_sha256": digest,
        "pipeline_count": len(designs),
        "candidate_families": families,
    }


def validate_aas_document_hypotheses(result):
    """Validate AAS R4.7 source spans, candidate contracts and receipt digest."""
    if not isinstance(result, Mapping):
        _reject("P1C_AAS_RESULT_NOT_MAPPING")
    if result.get("schema") != AAS_SCHEMA or result.get("status") != "REVIEW_REQUIRED":
        _reject("P1C_AAS_RESULT_SCHEMA_OR_STATUS_UNSUPPORTED")
    if (
        result.get("execution_authorized") is not False
        or result.get("proposal_is_evidence") is not False
        or result.get("semantic_truth_verified") is not False
        or result.get("complete_document_coverage") is not False
        or result.get("complete_scope_verified") is not False
        or result.get("requires_operator_review") is not True
        or result.get("all_scope_clauses_included") is not True
    ):
        _reject("P1C_AAS_RESULT_SAFETY_FLAGS_INVALID")

    for field in ("document_sha256", "scope_sha256", "input_sha256", "receipt_sha256"):
        if not _is_sha(result.get(field)):
            _reject("P1C_AAS_RESULT_DIGEST_INVALID_" + field.upper())

    source_rows = result.get("source_evidence")
    if not isinstance(source_rows, list) or not 1 <= len(source_rows) <= 32:
        _reject("P1C_AAS_SOURCE_EVIDENCE_COUNT_INVALID")
    source = {}
    for span in source_rows:
        sid = _validate_span(span)
        if sid in source:
            _reject("P1C_AAS_DUPLICATE_EVIDENCE_ID")
        source[sid] = span

    candidates = result.get("candidates")
    if not isinstance(candidates, list) or not 1 <= len(candidates) <= 3:
        _reject("P1C_AAS_HYPOTHESIS_COUNT_INVALID")
    seen = set()
    for candidate in candidates:
        if not isinstance(candidate, Mapping):
            _reject("P1C_AAS_HYPOTHESIS_NOT_MAPPING")
        hid = candidate.get("id")
        family = candidate.get("family")
        support = candidate.get("support_status")
        scope = candidate.get("scope")
        if (
            type(hid) is not str
            or not re.fullmatch(r"H[1-3]", hid)
            or hid in seen
            or type(family) is not str
            or family not in FAMILY_POLICY
            or type(support) is not str
            or support not in _SUPPORT
            or type(scope) is not str
            or scope not in _SCOPE
        ):
            _reject("P1C_AAS_HYPOTHESIS_ID_FAMILY_OR_SCOPE_INVALID")
        seen.add(hid)

        driver, response = candidate.get("driver"), candidate.get("response")
        for channel in (driver, response):
            if (
                not isinstance(channel, Mapping)
                or type(channel.get("id")) is not str
                or not re.fullmatch(r"C[1-9][0-9]*", channel["id"])
                or type(channel.get("name")) is not str
                or not channel["name"]
                or type(channel.get("unit")) is not str
                or not channel["unit"]
                or set(channel.keys()) != {"id", "name", "unit"}
            ):
                _reject("P1C_AAS_HYPOTHESIS_CHANNEL_INVALID")
        if driver["id"] == response["id"]:
            _reject("P1C_AAS_HYPOTHESIS_DRIVER_EQUALS_RESPONSE")

        policy = FAMILY_POLICY[family]
        contract = candidate.get("simulator_contract")
        if not isinstance(contract, Mapping):
            _reject("P1C_AAS_SIMULATOR_CONTRACT_MISSING")
        for key in ("adapter", "inputs", "assumptions", "outputs"):
            if contract.get(key) != policy[key]:
                _reject("P1C_AAS_SIMULATOR_CONTRACT_MISMATCH")
        if (
            contract.get("requires_operator_model_review") is not True
            or contract.get("requires_simulation_bank") is not True
            or contract.get("ready_for_isgn") is not False
            or candidate.get("proposal_is_evidence") is not False
            or candidate.get("execution_authorized") is not False
        ):
            _reject("P1C_AAS_HYPOTHESIS_EXECUTION_GATE_INVALID")

        assumptions = candidate.get("assumption_codes")
        signals = candidate.get("signal_codes")
        if (
            not isinstance(assumptions, list)
            or any(type(value) is not str for value in assumptions)
            or len(set(assumptions)) != len(assumptions)
            or not set(policy["assumptions"]).issubset(assumptions)
            or not isinstance(signals, list)
            or any(type(value) is not str for value in signals)
            or len(set(signals)) != len(signals)
            or not set(policy["outputs"]).issubset(signals)
        ):
            _reject("P1C_AAS_HYPOTHESIS_REQUIREMENTS_MISSING")

        for field in ("evidence", "contradictions"):
            refs = candidate.get(field)
            if not isinstance(refs, list) or len(refs) > 4:
                _reject("P1C_AAS_HYPOTHESIS_EVIDENCE_LIST_INVALID")
            ids = set()
            for ref in refs:
                sid = _validate_span(ref)
                if sid in ids or sid not in source:
                    _reject("P1C_AAS_HYPOTHESIS_EVIDENCE_ID_INVALID")
                ids.add(sid)
                original = source[sid]
                for key in ("start", "end", "text", "sha256"):
                    if ref.get(key) != original.get(key):
                        _reject("P1C_AAS_HYPOTHESIS_EVIDENCE_NOT_BOUND_TO_SOURCE")
        if support == "TEXT_SUPPORTED" and (
            not candidate["evidence"] or candidate["contradictions"]
        ):
            _reject("P1C_AAS_TEXT_SUPPORTED_WITHOUT_CLEAN_EVIDENCE")
        if support == "CONTRADICTED" and not candidate["contradictions"]:
            _reject("P1C_AAS_CONTRADICTED_WITHOUT_COUNTER_EVIDENCE")

    receipt_body = {
        "schema": RECEIPT_SCHEMA,
        "document_sha256": result["document_sha256"],
        "scope_sha256": result["scope_sha256"],
        "input_sha256": result["input_sha256"],
        "evidence": [
            {key: span[key] for key in ("id", "start", "end", "sha256")}
            for span in source_rows
        ],
        "hypotheses_sha256": _digest(candidates),
    }
    if _digest(receipt_body) != result["receipt_sha256"]:
        _reject("P1C_AAS_RECEIPT_DIGEST_MISMATCH")

    return {
        "document_sha256": result["document_sha256"],
        "scope_sha256": result["scope_sha256"],
        "input_sha256": result["input_sha256"],
        "receipt_sha256": result["receipt_sha256"],
        "candidate_count": len(candidates),
        "candidates": candidates,
    }


def compile_aas_mechanism_hints(result, pipeline_study=None):
    """Compile review-only physical feature requirements; never run a model."""
    validated = validate_aas_document_hypotheses(result)
    study = None if pipeline_study is None else _validate_pipeline_study(pipeline_study)

    hints = []
    for candidate in validated["candidates"]:
        family = candidate["family"]
        policy = FAMILY_POLICY[family]
        support = candidate["support_status"]
        if support == "CONTRADICTED":
            action = "RETAIN_AS_COUNTER_HYPOTHESIS"
        elif family == "unknown":
            action = "DOMAIN_EXPERT_FORMALIZATION_REQUIRED"
        else:
            action = "OPERATOR_REVIEW_AND_DISCRIMINATING_TEST_REQUIRED"
        hints.append({
            "hypothesis_id": candidate["id"],
            "family": family,
            "support_status": support,
            "scope": candidate["scope"],
            "driver_channel": dict(candidate["driver"]),
            "response_channel": dict(candidate["response"]),
            "evidence_sha256": [row["sha256"] for row in candidate["evidence"]],
            "contradiction_sha256": [row["sha256"] for row in candidate["contradictions"]],
            "feature_code": policy["outputs"][0],
            "feature_requirements": list(policy["feature_requirements"]),
            "data_requirements": list(policy["data_requirements"]),
            "solver_owner": policy["solver_owner"],
            "solver_status": policy["solver_status"],
            "autogen_feature_execution": "PLAN_ONLY_ADAPTER_NOT_IMPLEMENTED",
            "dor_execution": "BLOCKED_UNTIL_REVIEWED_FORWARD_SOLVER_AND_PARTICLE_BANK",
            "recommended_action": action,
            "execution_authorized": False,
        })

    return {
        "schema": SCHEMA,
        "status": "OPERATOR_REVIEW_REQUIRED",
        "source_aas_schema": AAS_SCHEMA,
        "source_document_sha256": validated["document_sha256"],
        "source_scope_sha256": validated["scope_sha256"],
        "source_input_sha256": validated["input_sha256"],
        "source_receipt_sha256": validated["receipt_sha256"],
        "source_hypothesis_count": validated["candidate_count"],
        "pipeline_study": study,
        "candidate_hints": hints,
        "pipeline_policy": {
            "source_role_allowed": "TRAIN_ONLY",
            "validation_access_allowed": False,
            "calibration_access_allowed": False,
            "final_access_allowed": False,
            "hypotheses_are_training_labels": False,
            "model_family_filter_applied": False,
            "candidate_families_unchanged": True,
            "candidate_families": [] if study is None else study["candidate_families"],
            "torch_like_role": "PREDECLARED_ALGORITHM_PROVIDER_ONLY",
            "dor_role": "ACTIVE_EVIDENCE_PLANNER_ONLY",
        },
        "additional_llm_calls": 0,
        "additional_llm_tokens": 0,
        "execution_authorized": False,
        "independent_model_validation": False,
        "production_qualified": False,
        "requires_operator_review": True,
    }
