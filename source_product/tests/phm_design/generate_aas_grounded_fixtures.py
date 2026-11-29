"""Generate actual R4.12 producer receipts from pinned AAS checkout (CI only)."""
import json
import sys
from pathlib import Path
from scripts.server import diagnostic_hypothesis_evidence as e
from scripts.server import diagnostic_mechanism_planner as p

def row(cid,document,metadata):
    result=e.select_grounded_candidates({"document":document,"authorized":True,"metadata":metadata})
    scope=p.normalize({**metadata,"mechanism":"evidence-first local extraction"})
    del scope["mechanism"]
    return {"id":cid,"document":document,"goal":metadata["goal"],"scope_metadata":scope,"result":result}

def main():
    cohort=json.loads(Path("tests/p1c_r411_selector_cases.json").read_text(encoding="utf-8"))
    cases={c["id"]:c for c in cohort["cases"]}
    positive=[row(cid,cases[cid]["document"],cases[cid]["metadata"]) for cid in ("S01","S02","S07")]
    negative=[row(cid,cases[cid]["document"],cases[cid]["metadata"]) for cid in ("S05","S06","S08")]
    meta={"equipment":"actuator","goal":"检查 wheel_speed 的动态滞后","time_column":"time_s",
          "label_column":"fault_label","context_column":"mode","observable_confirmed":True,
          "observations":[{"name":"torque_cmd","unit":"N m"},{"name":"wheel_speed","unit":"rpm"}]}
    positive.append(row("explicit_lag","torque_cmd 到 wheel_speed 的响应存在动态滞后。",meta))
    assert all(x["result"]["selection_status"]=="SELECTED_LOCALLY" for x in positive)
    assert all(x["result"]["selection_status"]=="CLARIFICATION_REQUIRED" for x in negative)
    # S03 selects a relevant candidate but retains ambiguous source mapping.
    # Preserve the original AAS result and require downstream rejection.
    unresolved=row("S03",cases["S03"]["document"],cases["S03"]["metadata"])
    assert unresolved["result"]["selection_status"]=="SELECTED_LOCALLY"
    assert unresolved["result"]["questions"] and unresolved["result"]["rejections"]
    negative.append(unresolved)
    output=Path(sys.argv[1]);output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps({"positive":positive,"negative":negative},ensure_ascii=False,indent=2),encoding="utf-8")
    print("actual AAS receipts: positive",len(positive),"clarification",len(negative))
if __name__=="__main__":
    main()
