"""
conftest.py  ─  Shared pytest fixtures for the friendly-succotash test suite.

Placing fixtures here makes them available to every test file automatically
without any import required.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Ensure the project root is on sys.path so `from api.main import …` works
# regardless of where pytest is invoked from.
ROOT = Path(__file__).parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# ── raw synthetic dataframe (mimics CIC-IDS-2017 before cleaning) ─────────────
@pytest.fixture(scope="session")
def raw_df() -> pd.DataFrame:
    """
    200-row synthetic dataframe with:
    - 10 numeric features
    - 'Label' column (BENIGN / DDoS)
    - 'Flow ID' leakage column
    - A few NaN / inf values and duplicate rows
    Mirrors the messy state of raw CIC-IDS-2017 CSVs.
    """
    rng = np.random.default_rng(42)
    n = 200
    data = np.abs(rng.normal(50, 20, (n, 10)))
    df = pd.DataFrame(data, columns=[f"feature_{i}" for i in range(10)])

    # 90 % BENIGN / 10 % attack
    df["Label"] = ["BENIGN"] * 180 + ["DDoS"] * 20
    df["Flow ID"] = "fake_flow_id"

    # Inject a handful of NaN / inf to test cleaning
    df.loc[0, "feature_0"] = np.nan
    df.loc[1, "feature_1"] = np.inf
    df.loc[2, "feature_2"] = -np.inf

    # One duplicate row
    df = pd.concat([df, df.iloc[[3]]], ignore_index=True)
    return df


# ── cleaned dataframe (apply the same logic as train.py) ─────────────────────
@pytest.fixture(scope="session")
def clean_df(raw_df: pd.DataFrame) -> pd.DataFrame:
    df = raw_df.copy()
    df.columns = df.columns.str.strip()
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.dropna(inplace=True)
    df.drop_duplicates(inplace=True)
    df["Label"] = df["Label"].str.strip()
    df["binary_label"] = (df["Label"] != "BENIGN").astype(int)
    df.drop(columns=["Label", "Flow ID"], inplace=True)
    return df
