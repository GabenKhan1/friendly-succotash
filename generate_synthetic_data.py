"""
generate_synthetic_data.py  ─  Creates a synthetic CIC-IDS-2017-like Parquet
                                file so the pipeline can be run end-to-end
                                without downloading the full 8 GB dataset.

The feature distributions and class imbalance (~90 % BENIGN) are loosely
calibrated against the real dataset statistics.

Usage
-----
python generate_synthetic_data.py --n_samples 50000 \
    --out ./data/processed/cic_ids_2017.parquet
"""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# 77 numeric features present in the real CIC-IDS-2017 dataset
FEATURE_NAMES = [
    "Destination Port", "Flow Duration", "Total Fwd Packets",
    "Total Backward Packets", "Total Length of Fwd Packets",
    "Total Length of Bwd Packets", "Fwd Packet Length Max",
    "Fwd Packet Length Min", "Fwd Packet Length Mean",
    "Fwd Packet Length Std", "Bwd Packet Length Max",
    "Bwd Packet Length Min", "Bwd Packet Length Mean",
    "Bwd Packet Length Std", "Flow Bytes/s", "Flow Packets/s",
    "Flow IAT Mean", "Flow IAT Std", "Flow IAT Max", "Flow IAT Min",
    "Fwd IAT Total", "Fwd IAT Mean", "Fwd IAT Std", "Fwd IAT Max",
    "Fwd IAT Min", "Bwd IAT Total", "Bwd IAT Mean", "Bwd IAT Std",
    "Bwd IAT Max", "Bwd IAT Min", "Fwd PSH Flags", "Bwd PSH Flags",
    "Fwd URG Flags", "Bwd URG Flags", "Fwd Header Length",
    "Bwd Header Length", "Fwd Packets/s", "Bwd Packets/s",
    "Min Packet Length", "Max Packet Length", "Packet Length Mean",
    "Packet Length Std", "Packet Length Variance", "FIN Flag Count",
    "SYN Flag Count", "RST Flag Count", "PSH Flag Count", "ACK Flag Count",
    "URG Flag Count", "CWE Flag Count", "ECE Flag Count",
    "Down/Up Ratio", "Average Packet Size", "Avg Fwd Segment Size",
    "Avg Bwd Segment Size", "Fwd Header Length.1", "Fwd Avg Bytes/Bulk",
    "Fwd Avg Packets/Bulk", "Fwd Avg Bulk Rate", "Bwd Avg Bytes/Bulk",
    "Bwd Avg Packets/Bulk", "Bwd Avg Bulk Rate", "Subflow Fwd Packets",
    "Subflow Fwd Bytes", "Subflow Bwd Packets", "Subflow Bwd Bytes",
    "Init_Win_bytes_forward", "Init_Win_bytes_backward",
    "act_data_pkt_fwd", "min_seg_size_forward",
    "Active Mean", "Active Std", "Active Max", "Active Min",
    "Idle Mean", "Idle Std", "Idle Max", "Idle Min",
]

ATTACK_TYPES = [
    "DDoS", "DoS Hulk", "PortScan", "DoS GoldenEye",
    "FTP-Patator", "SSH-Patator", "DoS slowloris",
    "DoS Slowhttptest", "Bot", "Web Attack  Brute Force",
    "Web Attack  XSS", "Infiltration", "Heartbleed",
]


def _make_benign(n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Benign traffic: broadly Gaussian, non-negative."""
    data = np.abs(rng.normal(loc=50, scale=30, size=(n, len(FEATURE_NAMES))))
    df = pd.DataFrame(data, columns=FEATURE_NAMES)
    df["Label"] = "BENIGN"
    return df


def _make_attack(n: int, attack_type: str, rng: np.random.Generator) -> pd.DataFrame:
    """
    Attack traffic: different mean/std per class to produce separable patterns.
    DDoS / DoS: very high packet rates (high Flow Packets/s).
    PortScan: many short flows (low Flow Duration, many SYN flags).
    Others:  moderate shift in feature space.
    """
    data = np.abs(rng.normal(loc=80, scale=40, size=(n, len(FEATURE_NAMES))))
    df = pd.DataFrame(data, columns=FEATURE_NAMES)

    if "DDoS" in attack_type or "DoS" in attack_type:
        df["Flow Packets/s"]   *= 5.0
        df["Flow Bytes/s"]     *= 4.0
        df["SYN Flag Count"]   *= 3.0
    elif attack_type == "PortScan":
        df["Flow Duration"]    *= 0.1
        df["SYN Flag Count"]   *= 8.0
        df["RST Flag Count"]   *= 5.0
    elif "Infiltration" in attack_type:
        # Infiltration blends in with normal traffic  — intentionally subtle
        data = np.abs(rng.normal(loc=52, scale=31, size=(n, len(FEATURE_NAMES))))
        df = pd.DataFrame(data, columns=FEATURE_NAMES)

    df["Label"] = attack_type
    return df


def generate(n_samples: int, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    n_benign = int(n_samples * 0.90)
    n_attack = n_samples - n_benign

    frames = [_make_benign(n_benign, rng)]

    # Distribute attack samples across classes (unequal, mirroring the real data)
    weights = np.array([0.30, 0.20, 0.15, 0.08, 0.06, 0.05,
                         0.04, 0.03, 0.03, 0.02, 0.02, 0.01, 0.01])
    weights /= weights.sum()
    counts = (weights * n_attack).astype(int)
    counts[-1] += n_attack - counts.sum()   # fix rounding remainder

    for attack_type, count in zip(ATTACK_TYPES, counts):
        if count > 0:
            frames.append(_make_attack(count, attack_type, rng))

    df = pd.concat(frames, ignore_index=True).sample(
        frac=1, random_state=seed
    ).reset_index(drop=True)

    logger.info(
        "Generated %d rows  |  Benign: %d  Attack: %d",
        len(df), (df["Label"] == "BENIGN").sum(), (df["Label"] != "BENIGN").sum(),
    )
    return df


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate synthetic CIC-IDS-2017 data")
    p.add_argument("--n_samples", type=int, default=50_000)
    p.add_argument("--seed",      type=int, default=42)
    p.add_argument(
        "--out", type=str,
        default="./data/processed/cic_ids_2017.parquet",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    df = generate(args.n_samples, args.seed)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False)
    logger.info("Synthetic data saved → %s", args.out)
