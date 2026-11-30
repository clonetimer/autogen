"""Actual AAS product producer -> autogen consumer, not mock receipts."""
import copy,json,os
from pathlib import Path
import pytest
from phm_design.industrial_contracts.aas_workbench_bridge import compile_aas_workbench_review
from phm_design.industrial_contracts.aas_mechanism_bridge import MechanismBridgeRejected,_digest

@pytest.fixture
def bundles():
    path=os.environ.get("AAS_WORKBENCH_FIXTURES")
    if not path:pytest.skip("pinned AAS product fixtures required")
    return json.loads(Path(path).read_text(encoding="utf-8"))

def test_consume_manual_review_and_keep_all_competitors(bundles):
    a=compile_aas_workbench_review(bundles["compare"])
    b=compile_aas_workbench_review(bundles["focus"])
    assert a["competition_candidate_ids"]==b["competition_candidate_ids"]==["H1","H2"]
    assert a["candidate_hints"]==b["candidate_hints"]
    assert a["competition_requirements"]==b["competition_requirements"]
    assert a["operator_research_action"]=="COMPARE"
    assert b["operator_focus_candidate_id"]=="H2"
    assert not a["execution_authorized"] and not b["physical_truth_verified"]
    assert a["additional_llm_tokens"]==b["additional_llm_tokens"]==0
    assert a["pipeline_policy"]["source_role_allowed"]=="TRAIN_ONLY"
    print("R1_PRODUCT_HANDOFF",json.dumps({"candidates":len(a["candidate_hints"]),
        "requirements":len(a["competition_requirements"]),
        "focus_preserves_requirements":True,"llm_tokens":0,"execution_authorized":False}))
def test_missing_numeric_solver_still_keeps_mechanism_requirements(bundles):
    out=compile_aas_workbench_review(bundles["unsupported_joint_solver"])
    assert len(out["candidate_hints"])==2 and not out["execution_authorized"]
def test_single_or_unadmitted_bundle_cannot_cross_competition_bridge(bundles):
    with pytest.raises(MechanismBridgeRejected):compile_aas_workbench_review(bundles["single"])
@pytest.mark.parametrize("change",["source","focus","plan","execution","review","handoff","goal","scope"])
def test_tampered_outer_or_inner_review_refused(bundles,change):
    b=copy.deepcopy(bundles["compare"])
    if change=="source":b["source"]["receipt_sha256"]="0"*64
    elif change=="focus":b["binding"]["focus_candidate_id"]="H2";b["binding_sha256"]=_digest(b["binding"])
    elif change=="plan":b["review_plan"]["tasks"]=[]
    elif change=="execution":b["execution_authorized"]=True
    elif change=="review":b["operator_review_declared"]=False
    elif change=="handoff":b["competition_handoff"]["competition_result"]["competition_candidate_ids"]=["H1"]
    elif change=="goal":b["competition_handoff"]["goal"]+=" changed";b["binding"]["competition_handoff_sha256"]=_digest(b["competition_handoff"]);b["binding_sha256"]=_digest(b["binding"])
    elif change=="scope":b["metadata"]["observations"][0]["unit"]="A"
    with pytest.raises(MechanismBridgeRejected):compile_aas_workbench_review(b)
