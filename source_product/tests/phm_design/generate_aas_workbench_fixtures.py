"""Generate real workbench bundles from pinned AAS product source."""
import json,sys
from pathlib import Path
from scripts.server import diagnostic_mechanism_workbench as w

def build(document,action,focus=None,goal="Investigate response_y after input changes."):
    p={"schema":w.REQUEST,"authorized":True,"document":document,
       "metadata":{"equipment":"synthetic actuator","goal":goal,
        "time_column":"time_s","label_column":"fault_label","context_column":"mode",
        "observable_confirmed":True,"observations":[{"name":"command_u","unit":"V"},{"name":"response_y","unit":"N"}]}}
    d=w.analyze(p)
    assert d["status"]=="READY_FOR_OPERATOR_REVIEW"
    return w.review({**p,"reviewed_input_sha256":d["input_sha256"],
        "reviewed_source_sha256":d["source_receipt_sha256"],"group_id":"G1",
        "action":action,"focus_candidate_id":focus,"operator_review_confirmed":True})
lag="command_u 到 response_y 的响应存在动态滞后。"
sat="command_u 到 response_y 的响应存在双侧饱和平台。"
hyst="command_u 到 response_y 的响应存在迟滞回线。"
rows={"compare":build(lag+"\n\n"+sat,"COMPARE"),
      "focus":build(lag+"\n\n"+sat,"FOCUS","H2"),
      "unsupported_joint_solver":build(lag+"\n\n"+hyst,"COMPARE"),
      "single":build(lag,"FOCUS","H1")}
assert all(rows[k]["competition_handoff"] for k in ("compare","focus","unsupported_joint_solver"))
assert rows["single"]["competition_handoff"] is None
p=Path(sys.argv[1]);p.parent.mkdir(parents=True,exist_ok=True)
p.write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding="utf-8")
print("R1_PRODUCT_FIXTURES",list(rows))
