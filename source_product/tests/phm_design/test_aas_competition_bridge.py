"""Actual pinned AAS receipts; conformance and requirement-coverage audit."""
import copy
import json
import os
from pathlib import Path
import pytest
from phm_design.industrial_contracts.aas_mechanism_bridge import (
    compile_aas_competition_hints, MechanismBridgeRejected, _digest,
)

@pytest.fixture(scope="module")
def rows():
    path=os.environ.get("AAS_COMPETITION_FIXTURES")
    if not path:pytest.skip("pinned AAS producer fixtures required")
    return json.loads(Path(path).read_text(encoding="utf-8"))

def kwargs(row):
    return {k:row[k] for k in ("source_result","document","goal","scope_metadata")}

def test_actual_competition_coverage_and_shared_requirements(rows):
    accepted=refused=full_coverage=focus_only_coverage=0
    per_candidate_count=unique_count=0
    for row in rows:
        result=row["result"]
        if result["status"]=="NEEDS_CLARIFICATION":
            with pytest.raises(MechanismBridgeRejected):
                compile_aas_competition_hints(result,**kwargs(row))
            refused+=1;continue
        hints=compile_aas_competition_hints(result,**kwargs(row))
        accepted+=1
        assert hints["competition_candidate_ids"]==result["competition_candidate_ids"]
        assert hints["additional_llm_calls"]==hints["additional_llm_tokens"]==0
        assert not hints["execution_authorized"] and not hints["physical_truth_verified"]
        assert not hints["focus_used_to_filter"] and not hints["pipeline_policy"]["model_family_filter_applied"]
        assert hints["pipeline_policy"]["source_role_allowed"]=="TRAIN_ONLY"
        expected={x["family"] for x in row["gold_candidates"]
                  if x["driver"]==result["competition_candidates"][0]["driver"]["name"]
                  and x["response"]==result["competition_candidates"][0]["response"]["name"]}
        actual={x["family"] for x in hints["candidate_hints"]}
        full_coverage+=int(actual==expected)
        # A deterministic single-candidate design is the counterfactual;
        # no learned accuracy claim. Coverage refers to declared families only.
        focus_only_coverage+=int({hints["candidate_hints"][0]["family"]}==expected)
        for h in hints["candidate_hints"]:
            for kind in ("feature_requirements","data_requirements"):
                for code in h[kind]:
                    assert any(x["kind"]==kind and x["code"]==code and h["hypothesis_id"] in x["candidate_ids"]
                               for x in hints["competition_requirements"])
        per_candidate_count+=hints["per_candidate_requirement_count"]
        unique_count+=hints["unique_requirement_count"]
    assert accepted==29 and refused==3 and full_coverage==29 and focus_only_coverage==0
    assert unique_count<per_candidate_count
    print("R416_AUTOGEN_COVERAGE",json.dumps({"cases":len(rows),"accepted":accepted,"refused":refused,
          "complete_competition_coverage":full_coverage,"single_candidate_complete_coverage":focus_only_coverage,
          "raw_requirement_entries":per_candidate_count,"shared_requirement_entries":unique_count,
          "llm_calls":0,"llm_tokens":0}))
    output=os.environ.get("AAS_COMPETITION_AUDIT")
    if output:
        Path(output).write_text(json.dumps({"accepted":accepted,"refused":refused,
            "complete_competition_coverage":full_coverage,"single_candidate_complete_coverage":focus_only_coverage,
            "raw_requirement_entries":per_candidate_count,"shared_requirement_entries":unique_count},indent=2),encoding="utf-8")

@pytest.mark.parametrize("change",["document","scope","source_receipt","source_span","candidate","execution","focus_policy","binding","omit"])
def test_competition_rejects_mutation(rows,change):
    row=copy.deepcopy(next(x for x in rows if x["result"]["status"]=="REVIEW_REQUIRED"))
    r=row["result"]
    if change=="document":row["document"]+=" changed"
    elif change=="scope":row["scope_metadata"]["equipment"]+=" changed"
    elif change=="source_receipt":row["source_result"]["receipt_sha256"]="f"*64
    elif change=="source_span":r["source_evidence"][0]["text"]+=" changed"
    elif change=="candidate":r["competition_candidates"][0]["driver"]["unit"]="changed"
    elif change=="execution":r["execution_authorized"]=True
    elif change=="focus_policy":r["focus_prunes_competitors"]=True
    elif change=="binding":r["binding_sha256"]="f"*64
    elif change=="omit":
        r["competition_candidates"].pop();r["competition_candidate_ids"].pop()
        r["binding"]["competitors_sha256"]=_digest(r["competition_candidates"])
        r["binding_sha256"]=_digest(r["binding"])
    with pytest.raises(MechanismBridgeRejected):compile_aas_competition_hints(r,**kwargs(row))

def test_focus_cannot_change_feature_requirements(rows):
    row=copy.deepcopy(next(x for x in rows if x["result"]["status"]=="REVIEW_REQUIRED"))
    r=row["result"];baseline=compile_aas_competition_hints(r,**kwargs(row))
    for cid in r["competition_candidate_ids"]:
        r["focus"]={"status":"SELECTED_BY_MODEL","candidate_ids":[cid],"generation_calls":1,
                    "usage":{"input_tokens":120,"output_tokens":7},"selection_receipt_sha256":"a"*64}
        assert compile_aas_competition_hints(r,**kwargs(row))==baseline
