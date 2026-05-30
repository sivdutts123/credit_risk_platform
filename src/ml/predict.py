"""Prediction utilities.

Provides helpers to load a saved model payload (model + features) and
produce probability scores and risk-category mapping.
"""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from typing import Tuple
from src.utils.config import DEFAULT_MODEL_PATH


def load_model(path: str = None):
    path = Path(path) if path is not None else Path(DEFAULT_MODEL_PATH)
    payload = joblib.load(path)
    model = payload.get("model")
    features = payload.get("features", [])
    return model, features


def predict_proba_from_model(model, X: pd.DataFrame) -> np.ndarray:
    """Return probability for the positive class.

    X must contain the same features used during training.
    """
    return model.predict_proba(X)[:, 1]


def map_risk(prob: float, thresholds: Tuple[float, float] = (0.33, 0.66)) -> str:
    """Map a probability (0..1) to a risk label.

    thresholds: (low_high) where
      prob <= thresholds[0] -> 'Low Risk'
      thresholds[0] < prob <= thresholds[1] -> 'Medium Risk'
      prob > thresholds[1] -> 'High Risk'
    """
    if prob <= thresholds[0]:
        return "Low Risk"
    if prob <= thresholds[1]:
        return "Medium Risk"
    return "High Risk"


def predict_dataframe(path: str = None, df: pd.DataFrame = None, thresholds: Tuple[float, float] = (0.33, 0.66)) -> pd.DataFrame:
    """Load model, select features, compute probabilities and risk labels.

    Returns a DataFrame with columns: features..., probability, risk_label
    """
    model, features = load_model(path)
    if df is None:
        raise ValueError("df must be provided")
    X = df[features]
    probs = predict_proba_from_model(model, X)
    out = df.copy()
    out["default_proba"] = probs
    out["risk_label"] = [map_risk(p, thresholds) for p in probs]
    return out

