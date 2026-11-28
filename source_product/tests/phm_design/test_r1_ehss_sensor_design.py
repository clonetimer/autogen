"""R1 research-only adapter fixtures; not EHSS validation or Stable qualification."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
P = Path(__file__).resolve().parents[2] / "scripts/ehss_sensor_design.py"
spec = importlib.util.spec_from_file_location("r1_adapter", P)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

class R1AdapterTests(unittest.TestCase):
    def setUp(self):
        self.t=np.arange(121)*.01
        self.x={k:np.sin(self.t+i)+i for i,k in enumerate(m.SENSORS)}
        self.cmd=self.t*.1
    def test_same_dimension(self):
        for g in m.GROUPS:
            self.assertEqual(m.features(self.t,self.x,self.cmd,g,"raw").shape,m.features(self.t,self.x,self.cmd,g,"physics").shape)
    def test_no_hidden_channels(self):
        a=m.features(self.t,self.x,self.cmd,"initial","physics")
        self.x[m.SENSORS[-1]]*=100
        np.testing.assert_equal(a,m.features(self.t,self.x,self.cmd,"initial","physics"))
    def test_bad_measurement(self):
        self.x[m.SENSORS[0]][80]=np.nan
        with self.assertRaises(ValueError): m.features(self.t,self.x,self.cmd,"initial","raw")
    def test_bad_clock(self):
        with self.assertRaises(ValueError): m.features(self.t+1,self.x,self.cmd,"initial","raw")
    def test_protected_role(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            (p/"dataset_manifest.json").write_text(json.dumps(dict(schema_version="ehss-diagnosis-dataset/1.3",scenario_count=1,finite=True)))
            (p/"scenario_index.csv").write_text("split,experiment_id\ntest,motion\n")
            with self.assertRaisesRegex(ValueError,"protected"): m.load(p)
    def test_command_required_in_both_views(self):
        c=self.cmd.copy();c[-1]=np.nan
        for v in ("raw","physics"):
            with self.assertRaises(ValueError): m.features(self.t,self.x,c,"initial",v)
    def test_fixed_feature_window(self):
        a=m.features(self.t,self.x,self.cmd,"initial","raw")
        self.x[m.SENSORS[0]][:59]+=1e6
        np.testing.assert_equal(a,m.features(self.t,self.x,self.cmd,"initial","raw"))

if __name__ == "__main__": unittest.main()
