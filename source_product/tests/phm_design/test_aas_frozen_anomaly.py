"""Frozen numeric replay, no fitting/deserialization of arbitrary objects."""
import importlib.util,json
from pathlib import Path
import unittest
import numpy as np
P=Path(__file__).resolve().parents[2]/"src/phm_design/industrial_contracts/normal_anomaly_design.py"
spec=importlib.util.spec_from_file_location("normal_design",P);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
def data(role,offset,n=120,d=3):
    return {"schema":m.SCHEMA,"role":role,"features":["c"+str(i) for i in range(d)],"rows":[{"id":offset+i+1,"context":"a" if i%2 else "b","values":[float(np.sin(i*.19)),float(2*np.sin(i*.19)+.02*np.cos(i*.39)),float(np.cos(i*.37))][:d]} for i in range(n)]}
class FrozenTests(unittest.TestCase):
    def test_exact_scores_after_json(self):
        for d in (1,3):
            rel={"kind":"affine_response","response":"c1","driver":"c0","response_unit":"rpm","driver_unit":"rpm","confirmed":True} if d>1 else None
            model=m.fit_normal_design(data("TRAIN",0,d=d),normal_confirmed=True,relation=rel)
            x=data("VALIDATION",200,d=d)
            x["rows"][0]["context"]="new"
            expected=model.score(x)
            for family in model.models:
                state=json.loads(json.dumps(m.freeze_candidate(model,family),allow_nan=False))
                for role in ("CALIBRATION","VALIDATION","FINAL","REPLAY"):
                    actual=m.score_frozen_candidate(state,{**x,"role":role})
                    self.assertEqual(actual["candidates"][family]["scores"],expected["candidates"][family]["scores"],family)
    def test_protected_roles_and_bad_tree(self):
        model=m.fit_normal_design(data("TRAIN",0),normal_confirmed=True)
        state=m.freeze_candidate(model,"isolation_forest")
        with self.assertRaises(ValueError):m.score_frozen_candidate(state,data("TRAIN",200))
        with self.assertRaises(ValueError):m.score_frozen_candidate(state,data("FINAL",0))
        tree=state["contexts"]["a"]["forest"]["trees"][0];tree["left"][0]=0
        with self.assertRaises(ValueError):m.score_frozen_candidate(state,data("FINAL",200))
if __name__=="__main__":unittest.main()
