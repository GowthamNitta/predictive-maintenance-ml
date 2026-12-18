"""Classify a single industrial sensor record with the saved model."""
import argparse
import json
from pathlib import Path
import joblib
import pandas as pd
import sklearn
from features import RAW_FEATURES

ROOT = Path(__file__).resolve().parent

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, default=ROOT/"models"/"predictive_maintenance.joblib")
    p.add_argument("--type", choices=["L","M","H"], required=True)
    p.add_argument("--air-temp", type=float, required=True, help="Air temperature in kelvin")
    p.add_argument("--process-temp", type=float, required=True, help="Process temperature in kelvin")
    p.add_argument("--rpm", type=float, required=True)
    p.add_argument("--torque", type=float, required=True, help="Torque in Nm")
    p.add_argument("--tool-wear", type=float, required=True, help="Tool wear in minutes")
    p.add_argument("--default-cutoff", action="store_true", help="Use 0.5 rather than the CV-tuned cutoff")
    a = p.parse_args()
    if not a.model.is_file():
        p.error("Model not found. Run python train.py first.")
    # Only load trusted, locally generated or project-distributed artifacts.
    bundle = joblib.load(a.model)
    if bundle["sklearn_version"] != sklearn.__version__:
        p.error("scikit-learn version differs from training. Install requirements.txt or retrain.")
    x = pd.DataFrame([[a.type,a.air_temp,a.process_temp,a.rpm,a.torque,a.tool_wear]], columns=RAW_FEATURES)
    score = float(bundle["pipeline"].predict_proba(x)[0,1])
    cutoff = .5 if a.default_cutoff else bundle["threshold"]
    print(json.dumps({"model":bundle["model_name"],"failure_score":round(score,6),
        "threshold":round(cutoff,6),"predicted_class":int(score>=cutoff),
        "prediction":"Failure flag" if score>=cutoff else "Normal flag",
        "note":"Educational classification score, not a calibrated probability or a production maintenance decision."},indent=2))

if __name__ == "__main__":
    main()
