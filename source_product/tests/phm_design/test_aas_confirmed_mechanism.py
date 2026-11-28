"""P1-B matched-observation mechanism fixtures."""
import importlib.util
from pathlib import Path
import unittest
import numpy as np
P=Path(__file__).resolve().parents[2]/"src/phm_design/industrial_contracts/normal_anomaly_design.py"
spec=importlib.util.spec_from_file_location("normal_design",P)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
def payload(role="TRAIN",offset=0,n=80,shift=0.,constant=False):
    return {"schema":m.SCHEMA,"role":role,"features":["cmd","meas"],"rows":[{"id":offset+i+1,"context":"pointing","values":[float(0 if constant else np.sin(i*.13)),float(2*(0 if constant else np.sin(i*.13))+.015*np.cos(i*.47)+shift)]} for i in range(n)]}
def relation(kind="affine_response"):
    return {"kind":kind,"response":"meas","driver":"cmd","response_unit":"rpm","driver_unit":"rpm","confirmed":True}
class MechanismTests(unittest.TestCase):
    def test_train_only_affine(self):
        tr=payload();d=m.fit_normal_design(tr,normal_confirmed=True,relation=relation())
        self.assertEqual(d.receipt["fit_calls"],4)
        p=d.receipt["candidates"][-1]["fitted_contexts"][0]["parameters"]
        self.assertAlmostEqual(p["slope"],2.,delta=.02)
        self.assertGreater(p["r2"],.99)
        self.assertTrue(d.receipt["mechanism_compiled"])
        self.assertEqual(d.features,["cmd","meas"])
        self.assertEqual(d.models["mechanism_residual"]["pointing"][0].n_features_in_,2)
        before=dict(p)
        r=d.score(payload("VALIDATION",100,shift=3.))
        self.assertGreater(np.median([v for v in r["candidates"]["mechanism_residual"]["scores"] if v is not None]),100)
        self.assertEqual(p,before)
    def test_tracking_and_units(self):
        r=relation("tracking_difference")
        d=m.fit_normal_design(payload(),normal_confirmed=True,relation=r)
        self.assertEqual(d.receipt["candidates"][-1]["fitted_contexts"][0]["parameters"]["slope"],1.)
        r["driver_unit"]="rad/s"
        with self.assertRaisesRegex(ValueError,"UNIT_MISMATCH"):m.fit_normal_design(payload(),normal_confirmed=True,relation=r)
    def test_no_extrapolation_or_unseen_context(self):
        d=m.fit_normal_design(payload(),normal_confirmed=True,relation=relation())
        x=payload("VALIDATION",100);x["rows"][0]["values"][0]=100.;x["rows"][1]["context"]="new"
        res=d.score(x)["candidates"]
        self.assertIsNone(res["mechanism_residual"]["scores"][0]);self.assertIsNone(res["mechanism_residual"]["scores"][1])
        self.assertIsNotNone(res["max_zscore"]["scores"][0])
    def test_refuse_weak_and_unconfirmed(self):
        d=m.fit_normal_design(payload(constant=True),normal_confirmed=True,relation=relation())
        self.assertFalse(d.receipt["mechanism_compiled"])
        self.assertEqual(d.receipt["candidates"][-1]["skipped_contexts"][0]["reason"],"AFFINE_SOURCE_EXCITATION_INSUFFICIENT")
        r=relation();r["confirmed"]=False
        with self.assertRaises(ValueError):m.fit_normal_design(payload(),normal_confirmed=True,relation=r)
        r=relation();r["response"]="label"
        with self.assertRaises(ValueError):m.fit_normal_design(payload(),normal_confirmed=True,relation=r)
    def test_no_final_fit_or_score(self):
        with self.assertRaises(ValueError):m.fit_normal_design(payload("FINAL"),normal_confirmed=True,relation=relation())
        d=m.fit_normal_design(payload(),normal_confirmed=True,relation=relation())
        with self.assertRaises(ValueError):d.score(payload("FINAL",100))
if __name__=="__main__":unittest.main()
