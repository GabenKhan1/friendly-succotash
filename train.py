"""
train.py  ─  XGBoost binary classifier for network intrusion detection
Dataset   :  CIC-IDS-2017 (TCP/IP flow features)
Author    :  GabenKhan1

Usage
-----
python train.py \
    --learning_rate 0.01 \
    --max_depth 6 \
    --reg_lambda 1.5 \
    --device auto \
    --data_path ./data/processed/cic_ids_2017.parquet
"""

import argparse
import json
import logging
import os
import random
import subprocess
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

# ── reproducibility ────────────────────────────────────────────────────────────
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
os.environ["PYTHONHASHSEED"] = str(SEED)


# ── logging  (create logs/ first so FileHandler never fails on import) ─────────
def _build_logger() -> logging.Logger:
    Path("logs").mkdir(exist_ok=True)
    fmt = "%(asctime)s [%(levelname)s] %(message)s"
    logging.basicConfig(
        level=logging.INFO,
        format=fmt,
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler("logs/train.log"),
        ],
    )
    return logging.getLogger(__name__)


logger = _build_logger()


# ── helpers ────────────────────────────────────────────────────────────────────
def _resolve_device(requested: str) -> str:
    """Return 'cuda' only when nvidia-smi confirms a GPU is present."""
    if requested == "cpu":
        return "cpu"
    try:
        r = subprocess.run(["nvidia-smi"], capture_output=True, timeout=5)
        if r.returncode == 0:
            return "cuda"
    except Exception:
        pass
    if requested == "cuda":
        logger.warning("CUDA requested but no GPU detected — falling back to cpu")
    return "cpu"


# ── CLI ────────────────────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train XGBoost IDS classifier")
    p.add_argument("--learning_rate", type=float, default=0.01)
    p.add_argument("--max_depth",     type=int,   default=6)
    p.add_argument("--reg_lambda",    type=float, default=1.5)
    p.add_argument("--n_estimators",  type=int,   default=1000)
    p.add_argument(
        "--device", type=str, default="auto",
        choices=["auto", "cuda", "cpu"],
        help="'auto' selects cuda when available, otherwise cpu",
    )
    p.add_argument(
        "--data_path", type=str,
        default="./data/processed/cic_ids_2017.parquet",
    )
    p.add_argument("--model_out", type=str, default="./models/xgb_ids.json")
    return p.parse_args()


# ── data ───────────────────────────────────────────────────────────────────────
def load_and_clean(data_path: str) -> tuple[pd.DataFrame, pd.Series]:
    logger.info("Loading dataset from %s", data_path)
    df = pd.read_parquet(data_path)
    logger.info("Raw shape: %s", df.shape)

    # CIC-IDS-2017 CSVs often ship with leading/trailing spaces in col names
    df.columns = df.columns.str.strip()

    # Flow-rate features can produce inf when flow duration == 0
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    n_before = len(df)
    df.dropna(inplace=True)
    logger.info("Dropped %d NaN/Inf rows", n_before - len(df))

    n_before = len(df)
    df.drop_duplicates(inplace=True)
    logger.info("Dropped %d duplicate rows", n_before - len(df))

    df["Label"] = df["Label"].str.strip()
    df["binary_label"] = (df["Label"] != "BENIGN").astype(int)

    # Remove identifier / IP columns to prevent data leakage
    leakage_cols = [
        "Label", "Flow ID", "Source IP", "Destination IP",
        "Timestamp", "Source Port", "Destination Port",
    ]
    df.drop(columns=[c for c in leakage_cols if c in df.columns], inplace=True)

    dist = Counter(df["binary_label"])
    logger.info(
        "Final shape: %s  |  Benign: %d  Attack: %d",
        df.shape, dist[0], dist[1],
    )
    return df.drop(columns=["binary_label"]), df["binary_label"]


def split_data(
    X: pd.DataFrame, y: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame,
           pd.Series,    pd.Series,    pd.Series]:
    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X, y, test_size=0.30, random_state=SEED, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp, test_size=0.50, random_state=SEED, stratify=y_tmp
    )
    logger.info(
        "Split  train=%d  val=%d  test=%d",
        len(X_train), len(X_val), len(X_test),
    )
    return X_train, X_val, X_test, y_train, y_val, y_test


# ── model ──────────────────────────────────────────────────────────────────────
def build_and_train(
    args: argparse.Namespace,
    X_train: pd.DataFrame, y_train: pd.Series,
    X_val:   pd.DataFrame, y_val:   pd.Series,
) -> xgb.XGBClassifier:

    # Calculate scale_pos_weight to handle the ~90 % BENIGN class imbalance.
    # The ratio forces the booster to penalise missed attacks more heavily.
    counter = Counter(y_train)
    spw = counter[0] / counter[1]
    logger.info("scale_pos_weight = %.4f", spw)

    device = _resolve_device(args.device)
    logger.info("Training on device: %s", device)

    clf = xgb.XGBClassifier(
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        learning_rate=args.learning_rate,
        tree_method="hist",           # histogram split: fast on large datasets
        device=device,
        reg_lambda=args.reg_lambda,   # L2 on leaf weights, tuned to 1.5
        scale_pos_weight=spw,         # compensate for class imbalance
        early_stopping_rounds=10,
        eval_metric="logloss",
        random_state=SEED,
    )

    logger.info("Training started …")
    clf.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=100,
    )
    logger.info("Best iteration: %d", clf.best_iteration)
    return clf


# ── evaluation ─────────────────────────────────────────────────────────────────
def evaluate(
    clf:    xgb.XGBClassifier,
    X_val:  pd.DataFrame, y_val:  pd.Series,
    X_test: pd.DataFrame, y_test: pd.Series,
) -> None:
    Path("logs").mkdir(exist_ok=True)

    for tag, Xs, ys in [("VAL", X_val, y_val), ("TEST", X_test, y_test)]:
        preds = clf.predict(Xs)
        proba = clf.predict_proba(Xs)[:, 1]
        f1    = f1_score(ys, preds, average="macro")
        auroc = roc_auc_score(ys, proba)
        cm    = confusion_matrix(ys, preds)

        logger.info("\n%s\n%s RESULTS\n%s", "=" * 50, tag, "=" * 50)
        logger.info("Macro-F1 : %.4f", f1)
        logger.info("AUROC    : %.4f", auroc)
        logger.info(
            "\n%s",
            classification_report(ys, preds, target_names=["BENIGN", "ATTACK"]),
        )
        logger.info("Confusion matrix:\n%s", cm)

        metrics = {
            "split":          tag,
            "macro_f1":       round(float(f1),    4),
            "auroc":          round(float(auroc), 4),
            "best_iteration": int(clf.best_iteration),
        }
        out = f"logs/metrics_{tag.lower()}.json"
        with open(out, "w") as fh:
            json.dump(metrics, fh, indent=2)
        logger.info("Metrics saved → %s", out)


# ── persistence ────────────────────────────────────────────────────────────────
def save_model(clf: xgb.XGBClassifier, model_out: str) -> None:
    Path(model_out).parent.mkdir(parents=True, exist_ok=True)
    clf.save_model(model_out)                              # native XGBoost format
    joblib.dump(clf, model_out.replace(".json", ".pkl"))   # sklearn wrapper
    logger.info("Model saved → %s", model_out)


# ── entry point ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    args = parse_args()
    X, y = load_and_clean(args.data_path)
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(X, y)
    clf = build_and_train(args, X_train, y_train, X_val, y_val)
    evaluate(clf, X_val, y_val, X_test, y_test)
    save_model(clf, args.model_out)
    logger.info("Done.")
