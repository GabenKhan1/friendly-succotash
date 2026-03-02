"""
mlflow_train.py  ─  Training pipeline wired to MLflow experiment tracking.
Author          :  GabenKhan1

Usage
-----
python mlflow_train.py \
    --learning_rate 0.01 \
    --max_depth 6 \
    --reg_lambda 1.5 \
    --device auto

View runs
---------
mlflow ui          # then open http://127.0.0.1:5000
"""

import argparse
import logging
import os
import random
from collections import Counter
from pathlib import Path

import mlflow
import mlflow.xgboost
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
os.environ["PYTHONHASHSEED"] = str(SEED)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MLflow-tracked XGBoost training")
    p.add_argument("--learning_rate", type=float, default=0.01)
    p.add_argument("--max_depth",     type=int,   default=6)
    p.add_argument("--reg_lambda",    type=float, default=1.5)
    p.add_argument("--n_estimators",  type=int,   default=500)
    p.add_argument(
        "--device", type=str, default="auto",
        choices=["auto", "cuda", "cpu"],
    )
    p.add_argument(
        "--data_path", type=str,
        default="./data/processed/cic_ids_2017.parquet",
    )
    return p.parse_args()


def _resolve_device(requested: str) -> str:
    if requested == "cpu":
        return "cpu"
    try:
        import subprocess
        r = subprocess.run(["nvidia-smi"], capture_output=True, timeout=5)
        if r.returncode == 0:
            return "cuda"
    except Exception:
        pass
    return "cpu"


def main() -> None:
    args = parse_args()

    mlflow.set_experiment("xgb-ids-cicids2017")

    with mlflow.start_run() as run:
        logger.info("MLflow run ID: %s", run.info.run_id)
        mlflow.log_params(vars(args))

        # ── data ──────────────────────────────────────────────────────────
        df = pd.read_parquet(args.data_path)
        df.columns = df.columns.str.strip()
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        df.dropna(inplace=True)
        df["Label"] = df["Label"].str.strip()
        df["binary_label"] = (df["Label"] != "BENIGN").astype(int)
        df.drop(
            columns=[c for c in
                     ["Label", "Flow ID", "Source IP", "Destination IP",
                      "Timestamp", "Source Port", "Destination Port"]
                     if c in df.columns],
            inplace=True,
        )

        X = df.drop(columns=["binary_label"])
        y = df["binary_label"]

        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.20, random_state=SEED, stratify=y
        )

        # ── model ─────────────────────────────────────────────────────────
        counter = Counter(y_train)
        spw = counter[0] / counter[1]
        mlflow.log_metric("scale_pos_weight", round(spw, 4))

        device = _resolve_device(args.device)

        clf = xgb.XGBClassifier(
            n_estimators=args.n_estimators,
            max_depth=args.max_depth,
            learning_rate=args.learning_rate,
            tree_method="hist",
            device=device,
            reg_lambda=args.reg_lambda,
            scale_pos_weight=spw,
            early_stopping_rounds=10,
            eval_metric="logloss",
            random_state=SEED,
        )
        clf.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=100)

        # ── metrics ───────────────────────────────────────────────────────
        preds = clf.predict(X_val)
        proba = clf.predict_proba(X_val)[:, 1]
        f1    = f1_score(y_val, preds, average="macro")
        auroc = roc_auc_score(y_val, proba)

        mlflow.log_metric("val_macro_f1",    round(float(f1),    4))
        mlflow.log_metric("val_auroc",       round(float(auroc), 4))
        mlflow.log_metric("best_iteration",  int(clf.best_iteration))

        # ── log model (XGBoost 2.x — log the sklearn wrapper directly) ───
        # mlflow.xgboost.log_model expects an XGBModel, not a Booster
        mlflow.xgboost.log_model(
            clf,
            artifact_path="model",
            input_example=X_val.iloc[:1],
        )

        # Save locally as well
        Path("models").mkdir(exist_ok=True)
        clf.save_model("models/xgb_ids.json")

        logger.info(
            "Run %s  |  val Macro-F1=%.4f  AUROC=%.4f  best_iter=%d",
            run.info.run_id, f1, auroc, clf.best_iteration,
        )


if __name__ == "__main__":
    main()
