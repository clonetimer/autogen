"""Normal-only provider tests, synthetic fixture, no field qualification."""
import importlib.util
from pathlib import Path
import unittest
import numpy as np
P=Path(__file__).resolve().parents[2]/"src/phm_design/industrial_contracts/normal_anomaly_design.py"
s=importlib.util.spec_from_file_location("normal_anomaly_design",P)
m=importlib.util.module_from_spec(s);s.loader.exec_module(m)

def data(role="TRAIN",offset=0,n=60,dim=2):
    return {"schema":m.SCHEMA,"role":role,"features":["rw"+str(i) for i in range(dim)],"rows":[{"id":offset+i+1,"context":"pointing","values":[float(np.sin(i*(j+1)/5)) for j in range(dim)]} for i in range(n)]}
class ProviderTests(unittest.TestCase):
    def test_real_models(self):
        d=m.fit_normal_design(data(),normal_confirmed=True)
        self.assertEqual(d.receipt["fit_calls"],3)
        r=d.score(data("VALIDATION",100))
        self.assertEqual(set(r["candidates"]),{"max_zscore","pca_residual","isolation_forest"})
        self.assertTrue(all(np.isfinite(x["scores"]).all() for x in r["candidates"].values()))
        self.assertFalse(d.receipt["fault_performance_ranked"])
    def test_role_and_label_firewall(self):
        for role in ["CALIBRATION","VALIDATION","FINAL"]:
            with self.assertRaises(ValueError):m.fit_normal_design(data(role),normal_confirmed=True)
        x=data();x["rows"][0]["label"]=0
        with self.assertRaises(ValueError):m.fit_normal_design(x,normal_confirmed=True)
        with self.assertRaises(ValueError):m.fit_normal_design(data(),normal_confirmed=False)
    def test_inference_isolation(self):
        d=m.fit_normal_design(data(),normal_confirmed=True)
        with self.assertRaises(ValueError):d.score(data("FINAL",100))
        with self.assertRaises(ValueError):d.score(data("VALIDATION",0))
        x=data("VALIDATION",100);x["rows"][0]["context"]="new"
        self.assertTrue(all(v["scores"][0] is None for v in d.score(x)["candidates"].values()))
    def test_one_feature(self):
        d=m.fit_normal_design(data(dim=1),normal_confirmed=True)
        self.assertEqual(d.receipt["fit_calls"],2)
        self.assertNotIn("pca_residual",d.models)
    def test_sparse_context(self):
        x=data(n=19);d=m.fit_normal_design(x,normal_confirmed=True)
        self.assertEqual(d.receipt["status"],"INSUFFICIENT_TRAIN_CONTEXT")
        self.assertEqual(d.receipt["fit_calls"],0)
    def test_no_cross_context_pooling(self):
        x=data()
        for r in x["rows"][50:]:r["context"]="sparse"
        d=m.fit_normal_design(x,normal_confirmed=True)
        v=data("CALIBRATION",100);v["rows"][0]["context"]="sparse"
        self.assertTrue(all(z["scores"][0] is None for z in d.score(v)["candidates"].values()))
    def test_numeric_and_budget(self):
        x=data();x["rows"][0]["values"][0]=float("nan")
        with self.assertRaises(ValueError):m.fit_normal_design(x,normal_confirmed=True)
        x=data()
        for i,r in enumerate(x["rows"]):r["context"]="ctx"+str(i%9)
        with self.assertRaisesRegex(ValueError,"MAX_8"):m.fit_normal_design(x,normal_confirmed=True)
if __name__=="__main__":unittest.main()
