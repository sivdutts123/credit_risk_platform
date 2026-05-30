"""Training script for ML models.

Loads processed data, trains a RandomForestClassifier with class weights,
and saves the fitted model (and feature list) to the models directory.
"""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

from src.utils.config import DEFAULT_MODEL_PATH, RANDOM_SEED, TEST_SIZE, MODELS_DIR
from src.data.preprocessor import load_processed


def _choose_features(df: pd.DataFrame):
    # Prefer scaled columns created by the preprocessor
    preferred = [
        "age_s",
        "income_s",
        "credit_score_s",
        "dti_s",
        "income_per_loan_s",
        "num_loans",
    ]
    features = [c for c in preferred if c in df.columns]
    if not features:
        # Fallback to raw numeric columns
        fallback = ["age", "income", "credit_score", "dti", "income_per_loan", "num_loans"]
        features = [c for c in fallback if c in df.columns]
    return features


def train_and_save(model_path: str = None, test_size: float = TEST_SIZE, random_state: int = RANDOM_SEED):
    model_path = Path(model_path) if model_path is not None else Path(DEFAULT_MODEL_PATH)
    Path(MODELS_DIR).mkdir(parents=True, exist_ok=True)

    df = load_processed()
    if "defaulted" not in df.columns:
        raise ValueError("Processed data must contain 'defaulted' target column")

    features = _choose_features(df)
    if not features:
        raise ValueError("No feature columns found in processed data")

    X = df[features]
    y = df["defaulted"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # compute class weights explicitly
    classes = np.unique(y_train)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    class_weight = {int(c): float(w) for c, w in zip(classes, weights)}

    clf = RandomForestClassifier(n_estimators=200, random_state=random_state, class_weight=class_weight)
    clf.fit(X_train, y_train)

    # Save both model and feature list so predict can select the same columns
    payload = {"model": clf, "features": features}
    joblib.dump(payload, model_path)

    # quick report
    try:
        proba = clf.predict_proba(X_test)[:, 1]
        from src.ml.evaluate import compute_metrics

        metrics = compute_metrics(y_test, proba)
        print("Evaluation on holdout:", metrics)
    except Exception:
        print("Trained model saved, but evaluation failed to run")

    print(f"Model saved to {model_path}")
    return model_path


if __name__ == "__main__":
    train_and_save()


def load_or_train(model_path: str = None):
    """Attempt to load a saved model payload; if loading fails, retrain and save a fresh model.

    Returns the loaded payload dict {"model": model, "features": [...]}
    """
    import joblib

    model_path = Path(model_path) if model_path is not None else Path(DEFAULT_MODEL_PATH)
    try:
        payload = joblib.load(model_path)
        # basic validation
        if not isinstance(payload, dict) or "model" not in payload:
            raise ValueError("Invalid model payload format")
        return payload
    except Exception as e:
        print(f"Failed to load model payload from {model_path}: {e}. Retraining a fresh model...")
        # retrain and save
        train_and_save(model_path=str(model_path), test_size=TEST_SIZE, random_state=RANDOM_SEED)
        try:
            payload = joblib.load(model_path)
            if not isinstance(payload, dict) or "model" not in payload:
                raise ValueError("Invalid model payload after retraining")
            return payload
        except Exception as e2:
            # give a clear error if retraining also fails
            raise RuntimeError(f"Failed to load model after retraining: {e2}")
