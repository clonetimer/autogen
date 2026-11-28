"""Compare two full pytest JUnit receipts; no tests skipped or reclassified."""
import json,sys
from pathlib import Path
from xml.etree import ElementTree as ET

def read(path):
    out={}
    for x in ET.parse(path).iter("testcase"):
        key=x.attrib.get("classname","")+"::"+x.attrib["name"]
        assert key not in out,key
        state=next((k for k in ("error","failure","skipped") if x.find(k) is not None),"passed")
        out[key]={"state":state}
        if state in ("error","failure"):
            el=x.find(state)
            out[key]["type"]=el.attrib.get("type","")
            # Keep original message; paths can differ between the two checkouts.
            out[key]["message"]=el.attrib.get("message","")
    return out
root=Path(sys.argv[1])
b=read(root/"baseline.xml");c=read(root/"candidate.xml")
rc=json.loads((root/"exit_codes.json").read_text())
assert rc["baseline"] in (0,1) and rc["candidate"] in (0,1),rc
missing=sorted(set(b)-set(c))
added=sorted(set(c)-set(b))
changed={k:{"before":b[k],"after":c[k]} for k in b.keys()&c.keys() if b[k]["state"]!=c[k]["state"] or (b[k]["state"] in ("failure","error") and b[k].get("type")!=c[k].get("type"))}
base_failed={k:v for k,v in b.items() if v["state"] in ("failure","error")}
cand_failed={k:v for k,v in c.items() if v["state"] in ("failure","error")}
new_bad={k:c[k] for k in added if c[k]["state"]!="passed"}
from collections import Counter
report={"scope":"Additional Windows legacy full-suite attribution, not an all-green Windows gate. Both complete suites executed; original release checks remain separate.","baseline_commit":"368bb7c9db0936feb07730e86bb4a8efcc00c7bf","candidate_commit":(root/"candidate-revision.txt").read_text().strip(),"exit_codes":rc,"baseline_counts":dict(Counter(v["state"] for v in b.values())),"candidate_counts":dict(Counter(v["state"] for v in c.values())),"baseline_failures":base_failed,"candidate_failures":cand_failed,"missing":missing,"added":added,"changed_status_or_type":changed,"new_nonpassing":new_bad}
report["no_new_regression"]=not missing and not changed and not new_bad and len(added)==7 and set(base_failed)==set(cand_failed)
(root/"attribution.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
print(json.dumps({k:v for k,v in report.items() if k not in ("baseline_failures","candidate_failures")},indent=2))
assert report["no_new_regression"],"Windows legacy regression differs from baseline; keep merge blocked"
