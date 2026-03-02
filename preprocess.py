"""
preprocess.py  ─  Merge and clean CIC-IDS-2017 raw CSV files into a
                  single Parquet file ready for train.py.

Usage
-----
python preprocess.py \
    --raw_dir  ./data/raw \
    --out      ./data/processed/cic_ids_2017.parquet
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Merge CIC-IDS-2017 CSV files into a clean Parquet"
    )
    p.add_argument("--raw_dir", type=str, default="./data/raw")
    p.add_argument(
        "--out", type=str,
        default="./data/processed/cic_ids_2017.parquet",
    )
    return p.parse_args()


def load_raw_csvs(raw_dir: str) -> pd.DataFrame:
    csv_files = sorted(Path(raw_dir).glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {raw_dir!r}")
    logger.info("Found %d CSV file(s)", len(csv_files))
    frames = []
    for f in csv_files:
        logger.info("  Reading %s", f.name)
        df = pd.read_csv(f, encoding="latin-1", low_memory=False)
        frames.append(df)
    combined = pd.concat(frames, ignore_index=True)
    logger.info("Combined shape: %s", combined.shape)
    return combined


def clean(df: pd.DataFrame) -> pd.DataFrame:
    # CIC-IDS-2017 columns have trailing/leading spaces
    df.columns = df.columns.str.strip()

    # Some flow-rate features (e.g. packets/s) become inf when duration == 0
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    n = len(df)
    df.dropna(inplace=True)
    logger.info("Removed %d rows with NaN/Inf", n - len(df))

    n = len(df)
    df.drop_duplicates(inplace=True)
    logger.info("Removed %d duplicate rows", n - len(df))

    df["Label"] = df["Label"].str.strip()
    logger.info(
        "Label distribution:\n%s",
        df["Label"].value_counts().to_string(),
    )
    return df


def save(df: pd.DataFrame, out_path: str) -> None:
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    logger.info("Saved %d rows → %s", len(df), out_path)


if __name__ == "__main__":
    args = parse_args()
    df = load_raw_csvs(args.raw_dir)
    df = clean(df)
    save(df, args.out)
    logger.info("Preprocessing complete.")
