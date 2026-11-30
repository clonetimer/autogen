"""Read-only consumer of the AAS mechanism workbench review bundle.

Only the independently admitted competition handoff can be consumed. The
outer manual review declaration is integrity-bound, not a signature or
execution permission. Preserve every competing mechanism and reject stale
or inconsistent nested receipts. No training, model calls or source edits.
"""
from collections.abc import Mapping
from .aas_mechanism_bridge import (
    compile_aas_competition_hints, _digest, _is_sha, _reject,
)

SCHEMA="AAS-MECHANISM-WORKBENCH-REVIEW/1"

def compile_aas_workbench_review(bundle, *, pipeline_study=None):
    if (not isinstance(bundle,Mapping) or bundle.get("schema")!=SCHEMA
        or bundle.get("status")!="OPERATOR_REVIEW_DECLARED"
        or bundle.get("operator_review_declared") is not True
        or bundle.get("all_same_pair_candidates_retained") is not True
        or any(bundle.get(k) is not False for k in
               ("focus_prunes_competitors","complete_goal_coverage_verified",
                "hypothesis_space_coverage_complete","execution_authorized",
                "semantic_truth_verified","physical_truth_verified","production_qualified"))
        or type(bundle.get("generation_calls")) is not int or bundle["generation_calls"]!=0):
        _reject("P1C_WORKBENCH_REVIEW_STATUS_INVALID")
    binding=bundle.get("binding"); handoff=bundle.get("competition_handoff")
    if not isinstance(binding,Mapping) or not isinstance(handoff,Mapping):
        _reject("P1C_WORKBENCH_NO_ADMITTED_COMPETITION")
    if set(binding)!={"schema","input_sha256","source_receipt_sha256","group_id","candidate_ids",
                     "action","focus_candidate_id","review_plan_sha256","contrast_sha256",
                     "scope_sha256","competition_handoff_sha256"}:
        _reject("P1C_WORKBENCH_BINDING_INVALID")
    if (binding["schema"]!=SCHEMA or not _is_sha(binding["input_sha256"])
        or _digest(binding)!=bundle.get("binding_sha256")
        or _digest(handoff)!=binding["competition_handoff_sha256"]
        or set(handoff)!={"source_result","competition_result","document","goal","scope_metadata"}
        or handoff["source_result"]!=bundle.get("source")
        or handoff["document"]!=bundle.get("document")
        or handoff["scope_metadata"]!=bundle.get("metadata")
        or _digest(bundle.get("metadata"))!=binding["scope_sha256"]
        or _digest(bundle.get("contrast_requirements"))!=binding["contrast_sha256"]):
        _reject("P1C_WORKBENCH_RECEIPT_MISMATCH")
    source=handoff["source_result"]; cp=handoff["competition_result"]
    group=bundle.get("group"); plan=bundle.get("review_plan")
    if any(not isinstance(x,Mapping) for x in (source,cp,group,plan)):
        _reject("P1C_WORKBENCH_SOURCE_INVALID")
    if (source.get("receipt_sha256")!=binding["source_receipt_sha256"]
        or group.get("id")!=binding["group_id"]
        or group.get("candidates")!=cp.get("competition_candidates")
        or cp.get("competition_candidate_ids")!=binding["candidate_ids"]
        or plan!=cp.get("review_plan")
        or plan.get("plan_sha256")!=binding["review_plan_sha256"]):
        _reject("P1C_WORKBENCH_SCOPE_MISMATCH")
    ids=binding["candidate_ids"]
    if not isinstance(ids,list) or len(ids)<2 or len(set(ids))!=len(ids):
        _reject("P1C_WORKBENCH_COMPETITION_INVALID")
    action=binding["action"]; focus=binding["focus_candidate_id"]
    if not ((action=="FOCUS" and isinstance(focus,str) and focus in ids)
            or (action=="COMPARE" and focus is None)):
        _reject("P1C_WORKBENCH_ACTION_INVALID")
    # Reuse the actual independently source-validating competition bridge.
    out=compile_aas_competition_hints(cp,source_result=source,
        document=handoff["document"],goal=handoff["goal"],
        scope_metadata=handoff["scope_metadata"],pipeline_study=pipeline_study)
    if out["competition_candidate_ids"]!=ids:
        _reject("P1C_WORKBENCH_COMPETITOR_LOST")
    return {**out,"source_workbench_binding_sha256":bundle["binding_sha256"],
            "operator_research_action":action,"operator_focus_candidate_id":focus,
            "operator_focus_is_priority_only":True,
            "execution_authorized":False,"physical_truth_verified":False}
