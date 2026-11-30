"""Generate actual R4.15 AAS competition/source receipts from pinned checkout."""
import json
import sys
from pathlib import Path
from scripts.server import diagnostic_competition_planner as c
from scripts.server import diagnostic_hypothesis_evidence as e
from scripts.server import diagnostic_mechanism_planner as p
from scripts.benchmark_p1c_r414 import COHORTS

def main():
    rows=[]
    for name,path,protocol in COHORTS:
        corpus=json.loads(Path(path).read_text(encoding="utf-8"))
        assert corpus["protocol"]==protocol
        for case in corpus["cases"]:
            payload={"document":case["document"],"metadata":case["metadata"],"authorized":True}
            scope=p.normalize({**case["metadata"],"mechanism":"evidence-first local extraction"});del scope["mechanism"]
            source=e.analyze(payload)
            plan=c.plan({**payload,"schema":c.PLAN_SCHEMA,"model_focus":False})
            rows.append({"id":case["id"],"cohort":name,"document":payload["document"],
                         "goal":case["metadata"]["goal"],"scope_metadata":scope,
                         "source_result":source,"result":plan,"gold_candidates":case["gold"]["candidates"]})
    assert len(rows)==32
    out=Path(sys.argv[1]);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding="utf-8")
    print("actual AAS competition receipts",len(rows))

if __name__=="__main__":main()
