"""Data loader module - generate synthetic datasets for testing.

This module provides a function to create a synthetic dataset that mimics
basic Home Credit Default Risk-style features for development and testing.
"""
from typing import Optional
import pandas as pd
import numpy as np
from src.utils.config import DATA_DIR, RANDOM_SEED
from pathlib import Path


def generate_synthetic(n_rows: int = 1000, seed: Optional[int] = None) -> pd.DataFrame:
    """Generate a synthetic dataset and return it as a DataFrame.

    Features included (simplified):
      - age: integer
      - income: float
      - credit_score: float
      - dti: debt-to-income ratio (float)
      - num_loans: integer
      - target (defaulted): 0/1

    The function also saves the raw CSV to DATA_DIR/raw_synthetic.csv for
    reproducibility.
    """
    if seed is None:
        seed = RANDOM_SEED
    rng = np.random.default_rng(seed)

    age = rng.integers(18, 80, size=n_rows)
    income = np.round(rng.normal(50000, 20000, size=n_rows).clip(5000, None), 2)
    credit_score = np.round(rng.normal(650, 70, size=n_rows).clip(300, 850), 1)
    # debt-to-income ratio between 0 and 1
    dti = np.round(np.clip(rng.normal(0.25, 0.15, size=n_rows), 0.0, 2.0), 3)
    num_loans = rng.integers(0, 8, size=n_rows)

    # simple risk heuristic for generating the target
    risk = (
        (age < 25).astype(int) * 0.05 +
        (income < 20000).astype(int) * 0.15 +
        (credit_score < 600).astype(int) * 0.25 +
        (dti > 0.4).astype(int) * 0.3 +
        (num_loans > 4).astype(int) * 0.1
    )
    # convert to probability and sample
    p = np.clip(risk, 0.01, 0.95)
    target = rng.binomial(1, p)

    df = pd.DataFrame(
        {
            "age": age,
            "income": income,
            "credit_score": credit_score,
            "dti": dti,
            "num_loans": num_loans,
            "defaulted": target,
        }
    )

    # ensure data dir exists and save raw
    Path(DATA_DIR).mkdir(parents=True, exist_ok=True)
    raw_path = Path(DATA_DIR) / "raw_synthetic.csv"
    df.to_csv(raw_path, index=False)

    return df


def load_csv(path: str) -> pd.DataFrame:
    """Load CSV into DataFrame."""
    return pd.read_csv(path)

