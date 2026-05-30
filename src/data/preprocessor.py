"""Data preprocessing utilities.

This module provides preprocessing for both synthetic and real datasets.
It maps common Kaggle columns to the internal feature set, performs
light feature engineering, scales numeric fields and persists the scaler
to `models/scaler.pkl`.
"""
from typing import Optional
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from pathlib import Path
from src.utils.config import DATA_DIR, MODELS_DIR
import joblib


def preprocess(df: pd.DataFrame, save: bool = True, processed_name: str = "processed_synthetic.csv") -> pd.DataFrame:
    """Preprocess DataFrame and optionally save processed CSV.

    - Detects Kaggle column names and maps into: age, income, credit_score, dti, num_loans, defaulted
    - Computes derived features and scales numeric columns
    - Persists scaler to `models/scaler.pkl`
    """
    df = df.copy()

    # Map common Kaggle fields
    if "DAYS_BIRTH" in df.columns and "age" not in df.columns:
        df["age"] = (-df["DAYS_BIRTH"]) / 365.25

    if "AMT_INCOME_TOTAL" in df.columns and "income" not in df.columns:
        df["income"] = df["AMT_INCOME_TOTAL"]

    ext_cols = [c for c in ("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3") if c in df.columns]
    if ext_cols and "credit_score" not in df.columns:
        ext_mean = df[ext_cols].mean(axis=1, skipna=True)
        df["credit_score"] = 300 + ext_mean * 550

    # DTI heuristics
    if "dti" not in df.columns:
        if "AMT_ANNUITY" in df.columns and "AMT_INCOME_TOTAL" in df.columns:
            monthly_income = df["AMT_INCOME_TOTAL"] / 12.0
            with np.errstate(divide="ignore", invalid="ignore"):
                dti = df["AMT_ANNUITY"] / monthly_income
            dti = dti.replace([np.inf, -np.inf], np.nan)
            if "AMT_CREDIT" in df.columns:
                fallback = df["AMT_CREDIT"] / df["AMT_INCOME_TOTAL"]
                dti[dti.isna()] = fallback[dti.isna()]
            df["dti"] = dti.fillna(0.0)
        elif "AMT_CREDIT" in df.columns and "AMT_INCOME_TOTAL" in df.columns:
            df["dti"] = (df["AMT_CREDIT"] / df["AMT_INCOME_TOTAL"]).fillna(0.0)
        else:
            df["dti"] = 0.0

    # num_loans proxy
    if "num_loans" not in df.columns:
        if "CNT_CHILDREN" in df.columns:
            df["num_loans"] = df["CNT_CHILDREN"].fillna(0).astype(int)
        elif "CNT_FAM_MEMBERS" in df.columns:
            df["num_loans"] = df["CNT_FAM_MEMBERS"].fillna(0).astype(int)
        else:
            df["num_loans"] = 0

    # target mapping
    if "defaulted" not in df.columns and "TARGET" in df.columns:
        df["defaulted"] = df["TARGET"].fillna(0).astype(int)

    # Ensure required cols
    for col in ["age", "income", "credit_score", "dti", "defaulted", "num_loans"]:
        if col not in df.columns:
            df[col] = np.nan if col != "num_loans" else 0

    # Drop rows missing essentials
    df = df.dropna(subset=["age", "income", "credit_score", "dti", "defaulted"]).reset_index(drop=True)

    # Cap and derive
    df["income"] = df["income"].clip(lower=0, upper=5_000_000)
    df["credit_score"] = df["credit_score"].clip(300, 850)
    df["age_bucket"] = pd.cut(df["age"], bins=[17, 25, 35, 50, 65, 100], labels=["18-25", "26-35", "36-50", "51-65", "66+"])
    df["income_per_loan"] = df["income"] / (df["num_loans"].replace(0, 1))

    # Scale numeric features and persist scaler
    numeric_cols = ["age", "income", "credit_score", "dti", "income_per_loan"]
    scaler = StandardScaler()
    df[[f + "_s" for f in numeric_cols]] = scaler.fit_transform(df[numeric_cols])

    Path(DATA_DIR).mkdir(parents=True, exist_ok=True)
    Path(MODELS_DIR).mkdir(parents=True, exist_ok=True)
    processed_path = Path(DATA_DIR) / processed_name
    if save:
        df.to_csv(processed_path, index=False)
        joblib.dump(scaler, Path(MODELS_DIR) / "scaler.pkl")

    return df


def load_processed(path: Optional[str] = None) -> pd.DataFrame:
    p = Path(path) if path is not None else Path(DATA_DIR) / "processed_synthetic.csv"
    return pd.read_csv(p)


