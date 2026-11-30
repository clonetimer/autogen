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


def _validate_candidates(result, *, evidence_first=False):
    source_rows = result.get("source_evidence")
    if not isinstance(source_rows, list) or not 1 <= len(source_rows) <= (512 if evidence_first else 32):
        _reject("P1C_AAS_SOURCE_EVIDENCE_COUNT_INVALID")
    source = {}
    for span in source_rows:
        sid = _validate_span(span)
        if sid in source:
            _reject("P1C_AAS_DUPLICATE_EVIDENCE_ID")
        source[sid] = span

    candidates = result.get("candidates")
    if not isinstance(candidates, list) or not 1 <= len(candidates) <= (6 if evidence_first else 3):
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
            or not re.fullmatch(r"H[1-6]" if evidence_first else r"H[1-3]", hid)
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
            expected = ("FIRST_ORDER_ARX1_INTEGER_DELAY/1" if evidence_first and family == "lagged_response" and key == "adapter" else policy[key])
            if contract.get(key) != expected:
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
            if not isinstance(refs, list) or len(refs) > (512 if evidence_first else 4):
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

    return source_rows, candidates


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

    source_rows, candidates = _validate_candidates(result)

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
    return _compile_validated_hints(validated, pipeline_study)


def _compile_validated_hints(validated, pipeline_study, *, source_schema=AAS_SCHEMA):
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
            "solver_status": ("FIRST_ORDER_ARX1_SCOPE_ONLY_REQUIRES_REVIEW"
                              if source_schema == "AAS-EVIDENCE-FIRST-HYPOTHESIS/1" and family == "lagged_response"
                              else policy["solver_status"]),
            "autogen_feature_execution": "PLAN_ONLY_ADAPTER_NOT_IMPLEMENTED",
            "dor_execution": "BLOCKED_UNTIL_REVIEWED_FORWARD_SOLVER_AND_PARTICLE_BANK",
            "recommended_action": action,
            "execution_authorized": False,
        })

    return {
        "schema": SCHEMA,
        "status": "OPERATOR_REVIEW_REQUIRED",
        "source_aas_schema": source_schema,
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


GROUND_SCHEMA = "AAS-EVIDENCE-FIRST-HYPOTHESIS/1"
GROUND_POLICY = "AAS-P1C-GOAL-GROUNDING/1"
GROUND_BRIDGE_SCHEMA = "phm.autogen.aas-grounded-mechanism-hints.v1"


def _validate_plan(plan, selected):
    if (not isinstance(plan, Mapping) or plan.get("schema") != "AAS-HYPOTHESIS-ADVISORY-PLAN/1"
        or not _is_sha(plan.get("plan_sha256"))
        or _digest({k: v for k,v in plan.items() if k != "plan_sha256"}) != plan["plan_sha256"]
        or plan.get("execution_authorized") is not False
        or plan.get("semantic_truth_verified") is not False
        or plan.get("hypothesis_space_coverage_complete") is not False
        or any(type(plan.get(k)) is not int or plan[k] != 0 for k in
               ("generation_calls","input_tokens","output_tokens","provider_invocations"))):
        _reject("P1C_AAS_GROUNDED_PLAN_INVALID")
    tasks = plan.get("tasks")
    if not isinstance(tasks,list) or not tasks or len(tasks)>32:
        _reject("P1C_AAS_GROUNDED_TASKS_INVALID")
    allowed = {c["id"]:c for c in selected}
    seen = set()
    reviewed = set()
    for task in tasks:
        if not isinstance(task,Mapping):
            _reject("P1C_AAS_GROUNDED_TASK_INVALID")
        tid, ids, deps = task.get("id"),task.get("candidate_ids"),task.get("depends_on")
        if (type(tid) is not str or not re.fullmatch(r"T[1-9][0-9]*",tid) or tid in seen
            or task.get("execution_authorized") is not False or task.get("requires_operator_review") is not True
            or not isinstance(ids,list) or not ids or any(type(x) is not str or x not in allowed for x in ids)
            or len(set(ids)) != len(ids)
            or not isinstance(deps,list) or any(type(x) is not str or x not in seen for x in deps)):
            _reject("P1C_AAS_GROUNDED_TASK_SCOPE_OR_DEPENDENCY_INVALID")
        seen.add(tid)
        if task.get("kind") == "review_hypothesis":
            if len(ids)!=1 or task.get("source_ids") != [x["id"] for x in allowed[ids[0]]["evidence"]]:
                _reject("P1C_AAS_GROUNDED_TASK_EVIDENCE_INVALID")
            reviewed.update(ids)
    if reviewed != set(allowed):
        _reject("P1C_AAS_GROUNDED_REVIEW_MISSING")


def validate_aas_grounded_hypotheses(result, *, document, goal, scope_metadata):
    """Validate the R4.12 local selection receipt against actual source text.

    Caller supplies the authorized local document, exact goal and AAS-normalized
    scope metadata. Digests are integrity bindings, not signatures or proof of
    semantic/physical correctness. The full source plan is referenced by digest;
    only the selected advisory plan is consumed/validated here.
    """
    if (not isinstance(result,Mapping) or result.get("schema") != GROUND_SCHEMA
        or result.get("status") != "REVIEW_REQUIRED"
        or result.get("selection_schema") != "AAS-CANDIDATE-SELECTION/1"
        or result.get("selection_policy") != GROUND_POLICY
        or result.get("selection_status") != "SELECTED_LOCALLY"
        or result.get("requires_operator_review") is not True
        or any(result.get(k) is not False for k in
               ("execution_authorized","semantic_truth_verified","complete_scope_verified",
                "complete_document_coverage","selection_is_diagnosis"))
        or result.get("questions") or result.get("rejections")
        or type(result.get("selection_generation_calls")) is not int
        or result["selection_generation_calls"] != 0
        or result.get("selection_provider") is not None
        or result.get("selection_model") is not None):
        _reject("P1C_AAS_GROUNDED_STATUS_OR_SAFETY_INVALID")
    for k in ("document_sha256","scope_sha256","receipt_sha256","selection_receipt_sha256"):
        if not _is_sha(result.get(k)):
            _reject("P1C_AAS_GROUNDED_DIGEST_INVALID")
    if (type(document) is not str or not 0 < len(document)<=40000
        or hashlib.sha256(document.encode("utf-8")).hexdigest()!=result["document_sha256"]
        or type(goal) is not str or not 0 < len(goal)<=1200):
        _reject("P1C_AAS_GROUNDED_ORIGINAL_DOCUMENT_OR_GOAL_INVALID")
    expected_meta={"equipment","goal","observations","time_column","label_column","context_column","observable_confirmed"}
    if (not isinstance(scope_metadata,Mapping) or set(scope_metadata)!=expected_meta
        or scope_metadata.get("observable_confirmed") is not True
        or scope_metadata.get("goal")!=goal.strip()
        or _digest(scope_metadata)!=result["scope_sha256"]):
        _reject("P1C_AAS_GROUNDED_SCOPE_MISMATCH")
    obs=scope_metadata.get("observations")
    if not isinstance(obs,list) or not 1<=len(obs)<=24:
        _reject("P1C_AAS_GROUNDED_OBSERVATIONS_INVALID")
    channels={}
    for i,row in enumerate(obs,1):
        if (not isinstance(row,Mapping) or set(row)!={"name","unit"}
            or any(type(row[k]) is not str or not row[k] for k in ("name","unit"))):
            _reject("P1C_AAS_GROUNDED_OBSERVATIONS_INVALID")
        cid="C"+str(i)
        channels[cid]={"id":cid,**row}
    if len({c["name"] for c in channels.values()}) != len(channels):
        _reject("P1C_AAS_GROUNDED_OBSERVATIONS_INVALID")

    spans,pool=_validate_candidates(result,evidence_first=True)
    if any(document[s["start"]:s["end"]]!=s["text"] or s["end"]>len(document) for s in spans):
        _reject("P1C_AAS_GROUNDED_SOURCE_NOT_BOUND_TO_DOCUMENT")
    for candidate in pool:
        if any(channels.get(candidate[k]["id"]) != candidate[k] for k in ("driver","response")):
            _reject("P1C_AAS_GROUNDED_CHANNEL_SCOPE_MISMATCH")
    by_id={c["id"]:c for c in pool}
    ids,selected=result.get("selected_candidate_ids"),result.get("selected_candidates")
    if (not isinstance(ids,list) or not ids or any(type(x) is not str or x not in by_id for x in ids)
        or len(set(ids))!=len(ids) or selected != [by_id[x] for x in ids]
        or any(c["support_status"]!="TEXT_SUPPORTED" for c in selected)):
        _reject("P1C_AAS_GROUNDED_SELECTION_NOT_BOUND_TO_POOL")
    local=result.get("goal_grounding")
    if (not isinstance(local,Mapping) or local.get("version")!=GROUND_POLICY
        or local.get("reason")!="GROUNDED"
        or local.get("selected_candidate_ids")!=sorted(ids)
        or local.get("requires_operator_review") is not True
        or local.get("execution_authorized") is not False
        or local.get("semantic_truth_verified") is not False):
        _reject("P1C_AAS_GROUNDED_GOAL_RECEIPT_INVALID")
    segments=local.get("segments")
    if not isinstance(segments,list) or not 1<=len(segments)<=8:
        _reject("P1C_AAS_GROUNDED_GOAL_SEGMENTS_INVALID")
    matched=set()
    for segment in segments:
        if (not isinstance(segment,Mapping) or segment.get("status")!="MATCHED"
            or type(segment.get("start")) is not int or type(segment.get("end")) is not int
            or not 0<=segment["start"]<segment["end"]<=len(goal)):
            _reject("P1C_AAS_GROUNDED_GOAL_SEGMENTS_INVALID")
        matches=segment.get("matched_candidate_ids")
        if not isinstance(matches,list) or len(matches)!=1 or matches[0] not in ids:
            _reject("P1C_AAS_GROUNDED_GOAL_SELECTION_MISMATCH")
        matched.update(matches)
        for k in ("channel_hits","family_hits"):
            hits=segment.get(k)
            if not isinstance(hits,list):
                _reject("P1C_AAS_GROUNDED_GOAL_SPAN_INVALID")
            for h in hits:
                if (not isinstance(h,Mapping) or type(h.get("start")) is not int or type(h.get("end")) is not int
                    or not segment["start"]<=h["start"]<h["end"]<=segment["end"]
                    or goal[h["start"]:h["end"]]!=h.get("text")):
                    _reject("P1C_AAS_GROUNDED_GOAL_SPAN_INVALID")
    if matched!=set(ids):
        _reject("P1C_AAS_GROUNDED_GOAL_SELECTION_MISMATCH")

    plan=result.get("advisory_plan")
    _validate_plan(plan, selected)
    receipt=result.get("selection_receipt")
    if not isinstance(receipt,Mapping) or any(not _is_sha(receipt.get(k)) for k in
            ("source_plan_sha256","vocabulary_sha256")):
        _reject("P1C_AAS_GROUNDED_SELECTION_RECEIPT_INVALID")
    source_receipt={"document_sha256":result["document_sha256"],"scope_sha256":result["scope_sha256"],
                    "candidate_sha256":_digest(pool),"plan_sha256":receipt["source_plan_sha256"]}
    if _digest(source_receipt)!=result["receipt_sha256"]:
        _reject("P1C_AAS_GROUNDED_SOURCE_RECEIPT_MISMATCH")
    expected={"schema":GROUND_POLICY,"source_receipt_sha256":result["receipt_sha256"],
              "source_plan_sha256":receipt["source_plan_sha256"],
              "source_document_sha256":result["document_sha256"],
              "goal_sha256":hashlib.sha256(goal.encode("utf-8")).hexdigest(),
              "vocabulary_sha256":receipt["vocabulary_sha256"],"candidate_pool_sha256":_digest(pool),
              "grounding_sha256":_digest(local),"selected_candidates_sha256":_digest(selected),
              "selected_plan_sha256":plan["plan_sha256"]}
    if dict(receipt)!=expected or _digest(expected)!=result["selection_receipt_sha256"]:
        _reject("P1C_AAS_GROUNDED_SELECTION_RECEIPT_MISMATCH")
    return {"document_sha256":result["document_sha256"],"scope_sha256":result["scope_sha256"],
            "input_sha256":None,"receipt_sha256":result["receipt_sha256"],
            "selection_receipt_sha256":result["selection_receipt_sha256"],
            "candidate_count":len(selected),"candidates":selected,
            "candidate_pool_count":len(pool)}


def compile_aas_grounded_mechanism_hints(result, *, document, goal, scope_metadata, pipeline_study=None):
    """Compile only the validated R4.12 local selected subset into review hints."""
    validated=validate_aas_grounded_hypotheses(result,document=document,goal=goal,scope_metadata=scope_metadata)
    hints=_compile_validated_hints(validated,pipeline_study,source_schema=GROUND_SCHEMA)
    return {**hints,"schema":GROUND_BRIDGE_SCHEMA,
            "source_selection_receipt_sha256":validated["selection_receipt_sha256"],
            "source_candidate_pool_count":validated["candidate_pool_count"],
            "source_selected_plan_sha256":result["advisory_plan"]["plan_sha256"],
            "source_policy":GROUND_POLICY,
            "physical_truth_verified":False}


COMPETITION_SCHEMA = "AAS-COMPETITION-PLAN/1"
COMPETITION_HINTS = "phm.autogen.aas-competition-hints.v1"


def compile_aas_competition_hints(result, *, source_result, document, goal,
                                  scope_metadata, pipeline_study=None):
    """Review-only requirements for EVERY admitted same-pair mechanism.

    The original extraction receipt is required, not just a client-provided
    selected subset. Hashes bind exact inputs but are not signatures, device
    provenance, or independent physical validation. Model focus is ignored
    as evidence; no estimator selection, training, or active execution.
    """
    if (not isinstance(result,Mapping) or result.get("schema")!=COMPETITION_SCHEMA
        or result.get("status") not in ("REVIEW_REQUIRED","REVIEW_REQUIRED_NO_JOINT_SOLVER")
        or result.get("reason")!="SAME_PAIR_ADMITTED"
        or result.get("requires_operator_review") is not True
        or result.get("focus_is_priority_not_evidence") is not True
        or any(result.get(k) is not False for k in
               ("focus_prunes_competitors","focus_changes_prior_weights","execution_authorized",
                "semantic_truth_verified","physical_truth_verified","hypothesis_space_coverage_complete"))
        or result.get("source_questions")!=[] or result.get("source_rejections")!=[]
        or type(result.get("numerical_provider_calls")) is not int or result["numerical_provider_calls"]!=0):
        _reject("P1C_AAS_COMPETITION_STATUS_OR_SAFETY_INVALID")
    if (not isinstance(source_result,Mapping) or source_result.get("schema")!=GROUND_SCHEMA
        or source_result.get("status")!="REVIEW_REQUIRED"
        or source_result.get("questions")!=[] or source_result.get("rejections")!=[]
        or source_result.get("requires_operator_review") is not True
        or any(source_result.get(k) is not False for k in
               ("execution_authorized","semantic_truth_verified","complete_document_coverage","complete_scope_verified"))):
        _reject("P1C_AAS_COMPETITION_SOURCE_INVALID")
    if (type(document) is not str or not 0<len(document)<=40000
        or type(goal) is not str or not 0<len(goal)<=1200
        or hashlib.sha256(document.encode("utf-8")).hexdigest()!=source_result.get("document_sha256")):
        _reject("P1C_AAS_COMPETITION_DOCUMENT_INVALID")
    keys={"equipment","goal","observations","time_column","label_column","context_column","observable_confirmed"}
    if (not isinstance(scope_metadata,Mapping) or set(scope_metadata)!=keys
        or scope_metadata.get("observable_confirmed") is not True or scope_metadata.get("goal")!=goal.strip()
        or _digest(scope_metadata)!=source_result.get("scope_sha256")):
        _reject("P1C_AAS_COMPETITION_SCOPE_INVALID")
    obs=scope_metadata["observations"]
    if not isinstance(obs,list) or not 1<=len(obs)<=24:
        _reject("P1C_AAS_COMPETITION_OBSERVATIONS_INVALID")
    channels={}
    for i,row in enumerate(obs,1):
        if (not isinstance(row,Mapping) or set(row)!={"name","unit"}
            or any(type(row[k]) is not str or not row[k] for k in ("name","unit"))):
            _reject("P1C_AAS_COMPETITION_OBSERVATIONS_INVALID")
        cid="C"+str(i);channels[cid]={"id":cid,**row}
    if len({c["name"] for c in channels.values()})!=len(channels):
        _reject("P1C_AAS_COMPETITION_OBSERVATIONS_INVALID")
    spans,pool=_validate_candidates(source_result,evidence_first=True)
    if (result.get("source_evidence")!=spans
        or any(s["end"]>len(document) or document[s["start"]:s["end"]]!=s["text"] for s in spans)
        or any(channels.get(c[k]["id"])!=c[k] for c in pool for k in ("driver","response"))):
        _reject("P1C_AAS_COMPETITION_SOURCE_BINDING_INVALID")
    full_plan=source_result.get("advisory_plan")
    _validate_plan(full_plan,pool)
    receipt={"document_sha256":source_result["document_sha256"],"scope_sha256":source_result["scope_sha256"],
             "candidate_sha256":_digest(pool),"plan_sha256":full_plan["plan_sha256"]}
    if _digest(receipt)!=source_result.get("receipt_sha256"):
        _reject("P1C_AAS_COMPETITION_SOURCE_RECEIPT_INVALID")
    selected=result.get("competition_candidates")
    ids=result.get("competition_candidate_ids")
    if not isinstance(selected,list) or not 2<=len(selected)<=3 or any(not isinstance(c,Mapping) for c in selected):
        _reject("P1C_AAS_COMPETITION_SUBSET_INVALID")
    by_id={c["id"]:c for c in pool}
    if (not isinstance(ids,list) or len(ids)!=len(selected)
        or any(type(x) is not str or x not in by_id for x in ids) or len(set(ids))!=len(ids)
        or selected!=[by_id[x] for x in ids]
        or any(c["support_status"]!="TEXT_SUPPORTED" or c["contradictions"] for c in selected)
        or len({c["family"] for c in selected})!=len(selected)):
        _reject("P1C_AAS_COMPETITION_SUBSET_INVALID")
    driver,response=selected[0]["driver"],selected[0]["response"]
    if any(c["driver"]!=driver or c["response"]!=response for c in selected):
        _reject("P1C_AAS_COMPETITION_PAIR_MISMATCH")
    # Never accept a subset that hides another same-pair candidate, even when
    # its binding and selected DAG have been rehashed consistently.
    same_pair=[c for c in pool if c["driver"]==driver and c["response"]==response]
    if selected!=same_pair:
        _reject("P1C_AAS_COMPETITION_COMPETITOR_OMITTED")
    name=response["name"]
    pattern=(r"(?<![A-Za-z0-9_])"+re.escape(name)+r"(?![A-Za-z0-9_])") if name.isascii() else re.escape(name)
    if not re.search(pattern,goal,re.I):
        _reject("P1C_AAS_COMPETITION_RESPONSE_NOT_GROUNDED")
    intent=result.get("intent")
    if (not isinstance(intent,Mapping) or intent.get("negative_or_missing_intent") is not False
        or intent.get("remaining_segment_boundary") is not False):
        _reject("P1C_AAS_COMPETITION_INTENT_UNRESOLVED")
    plan=result.get("review_plan")
    _validate_plan(plan,selected)
    available=result.get("numerical_adapter_available")
    if type(available) is not bool or (result["status"]=="REVIEW_REQUIRED")!=available:
        _reject("P1C_AAS_COMPETITION_ADAPTER_STATE_INVALID")
    if available:
        if ({c["family"] for c in selected}!={"lagged_response","saturation"} or len(spans)>24
            or any(c["scope"]!="lagged" for c in selected if c["family"]=="lagged_response")
            or any(c["scope"] not in ("all","conditional","unknown") for c in selected if c["family"]=="saturation")):
            _reject("P1C_AAS_COMPETITION_ADAPTER_STATE_INVALID")
        lag=next(c for c in selected if c["family"]=="lagged_response")
        sat=next(c for c in selected if c["family"]=="saturation")
        if (lag["simulator_contract"].get("model_scope")!="stable_scalar_first_order_integer_delay"
            or sat["simulator_contract"].get("model_scope")!="two_sided_static_memoryless"):
            _reject("P1C_AAS_COMPETITION_ADAPTER_STATE_INVALID")
    binding={"schema":COMPETITION_SCHEMA,"document_sha256":source_result["document_sha256"],
             "source_receipt_sha256":source_result["receipt_sha256"],"source_evidence_sha256":_digest(spans),
             "scope_sha256":source_result["scope_sha256"],"goal_sha256":_digest(goal),
             "candidate_pool_sha256":_digest(pool),"competitors_sha256":_digest(selected),
             "review_plan_sha256":plan["plan_sha256"],"numerical_adapter_available":available}
    if result.get("binding")!=binding or result.get("binding_sha256")!=_digest(binding):
        _reject("P1C_AAS_COMPETITION_BINDING_MISMATCH")
    validated={"document_sha256":binding["document_sha256"],"scope_sha256":binding["scope_sha256"],
               "input_sha256":None,"receipt_sha256":binding["source_receipt_sha256"],
               "candidate_count":len(selected),"candidates":selected}
    hints=_compile_validated_hints(validated,pipeline_study,source_schema=GROUND_SCHEMA)
    # Merge only requirements of the same directed pair and same category.
    # Keep per-family consumers so a shared data request cannot erase a
    # competitor-specific feature or change the candidate estimator family list.
    merged={}
    for hint in hints["candidate_hints"]:
        for kind in ("feature_requirements","data_requirements"):
            for code in hint[kind]:
                merged.setdefault((kind,code),[]).append(hint["hypothesis_id"])
    requirements=[{"kind":kind,"code":code,"candidate_ids":sorted(set(consumers)),
                   "execution_authorized":False}
                  for (kind,code),consumers in sorted(merged.items())]
    return {**hints,"schema":COMPETITION_HINTS,"source_aas_schema":COMPETITION_SCHEMA,
            "source_competition_binding_sha256":result["binding_sha256"],
            "source_review_plan_sha256":plan["plan_sha256"],
            "source_candidate_pool_count":len(pool),"competition_candidate_ids":ids,
            "competition_requirements":requirements,
            "per_candidate_requirement_count":sum(len(h["feature_requirements"])+len(h["data_requirements"]) for h in hints["candidate_hints"]),
            "unique_requirement_count":len(requirements),
            "focus_used_to_filter":False,"numerical_adapter_available":available,
            "physical_truth_verified":False}
