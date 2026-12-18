"""Run with python -m unittest discover -s tests -v from project root."""
import json
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from features import RAW_FEATURES, SensorFeatures
from train import best_threshold, metrics

ROOT=Path(__file__).resolve().parents[1]

class ProjectTests(unittest.TestCase):
    def setUp(self):
        self.x=pd.DataFrame([["M",298.1,308.6,1551,42.8,0]],columns=RAW_FEATURES)
    def test_feature_engineering(self):
        z=SensorFeatures().fit_transform(self.x)
        self.assertAlmostEqual(z["Power [W]"].iloc[0],2*np.pi*1551*42.8/60)
        self.assertAlmostEqual(z["Temperature difference [K]"].iloc[0],10.5)
        self.assertEqual(z["Wear-torque interaction"].iloc[0],0)
        self.assertNotIn("Target",z.columns)
    def test_invalid_type(self):
        x=self.x.copy(); x["Type"]="Unknown"
        with self.assertRaises(ValueError): SensorFeatures().fit_transform(x)
    def test_threshold_and_metrics(self):
        y=np.array([0,0,1,1]); s=np.array([.1,.2,.3,.9])
        t=best_threshold(y,s)
        self.assertAlmostEqual(t,.3)
        self.assertEqual(metrics(y,s,t)["tp"],2)
        self.assertEqual(metrics(y,s,t)["fn"],0)
    def test_exported_model_and_report(self):
        info=json.loads((ROOT/"results"/"summary.json").read_text())
        bundle=joblib.load(ROOT/"models"/"predictive_maintenance.joblib")
        self.assertEqual(bundle["model_name"],info["selected_model"])
        self.assertAlmostEqual(bundle["threshold"],info["test_tuned"]["threshold"])
        p=bundle["pipeline"].predict_proba(self.x)[0,1]
        self.assertTrue(0<=p<=1)
        for mode in ("test_default","test_tuned"):
            m=info[mode]
            self.assertEqual(sum(m[k] for k in ("tn","fp","fn","tp")),info["split"]["test_rows"])
            self.assertEqual(m["fn"]+m["tp"],info["split"]["test_failures"])
            self.assertAlmostEqual(m["recall"],m["tp"]/(m["tp"]+m["fn"]))
if __name__=="__main__":
    unittest.main()
