"""Input validation and feature engineering shared by training and inference."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

RAW_FEATURES = [
    "Type", "Air temperature [K]", "Process temperature [K]",
    "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]",
]
NUMERIC_FEATURES = RAW_FEATURES[1:] + ["Power [W]", "Temperature difference [K]", "Wear-torque interaction"]

def validate_features(frame):
    missing = set(RAW_FEATURES) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing input columns: {sorted(missing)}")
    x = frame[RAW_FEATURES].copy()
    if not x["Type"].isin(["L", "M", "H"]).all():
        raise ValueError("Type must be L, M or H.")
    for col in RAW_FEATURES[1:]:
        x[col] = pd.to_numeric(x[col], errors="raise")
    if not np.isfinite(x[RAW_FEATURES[1:]].to_numpy()).all():
        raise ValueError("Sensor readings must be finite numbers.")
    if (x[RAW_FEATURES[1:]] < 0).any().any():
        raise ValueError("Sensor readings must be non-negative.")
    return x

class SensorFeatures(BaseEstimator, TransformerMixin):
    """Retain raw sensors, add physics-inspired deterministic features."""
    def fit(self, X, y=None):
        validate_features(X)
        return self

    def transform(self, X):
        x = validate_features(X)
        x["Power [W]"] = 2 * np.pi * x["Rotational speed [rpm]"] * x["Torque [Nm]"] / 60
        x["Temperature difference [K]"] = x["Process temperature [K]"] - x["Air temperature [K]"]
        x["Wear-torque interaction"] = x["Tool wear [min]"] * x["Torque [Nm]"]
        return x
