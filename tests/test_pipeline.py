"""
tests/test_pipeline.py  ─  Unit + integration tests
Run: pytest tests/ -v
"""

from collections import Counter

import numpy as np
import pytest
import xgboost as xgb

# conftest.py at project root adds ROOT to sys.path,
# so these imports work when pytest is run from anywhere.
from api.main import BatchRequest, PredictionResponse, TrafficSample


# ═══════════════════════════════════════════════════════════════════
# Data-cleaning tests
# ═══════════════════════════════════════════════════════════════════
class TestDataCleaning:

    def test_no_nulls_after_clean(self, clean_df):
        assert clean_df.isnull().sum().sum() == 0, "NaN values remain after cleaning"

    def test_no_inf_after_clean(self, clean_df):
        numeric_vals = clean_df.select_dtypes(include=[np.number]).values
        assert not np.isinf(numeric_vals).any(), "Inf values remain after cleaning"

    def test_binary_label_only_zero_or_one(self, clean_df):
        unique = set(clean_df["binary_label"].unique())
        assert unique.issubset({0, 1}), f"Unexpected label values: {unique}"

    def test_benign_majority_class(self, clean_df):
        counter = Counter(clean_df["binary_label"])
        assert counter[0] > counter[1], "Expected BENIGN (0) to outnumber attacks (1)"

    def test_no_duplicate_rows(self, clean_df):
        n_dups = clean_df.duplicated().sum()
        assert n_dups == 0, f"Found {n_dups} duplicate rows after cleaning"

    def test_no_leakage_columns(self, clean_df):
        """Flow ID and Label must be absent after cleaning."""
        forbidden = {"Flow ID", "Label"}
        overlap = forbidden & set(clean_df.columns)
        assert not overlap, f"Leakage columns still present: {overlap}"

    def test_column_names_stripped(self, raw_df):
        stripped = raw_df.columns.str.strip()
        assert all(
            a == b for a, b in zip(raw_df.columns, stripped)
        ), "Column names have unexpected whitespace"


# ═══════════════════════════════════════════════════════════════════
# Model tests
# ═══════════════════════════════════════════════════════════════════
class TestModel:

    def test_scale_pos_weight_reflects_imbalance(self, clean_df):
        """SPW must equal benign_count / attack_count (≈9 for our fixture)."""
        c = Counter(clean_df["binary_label"])
        spw = c[0] / c[1]
        assert spw == pytest.approx(9.0, rel=0.15), f"Unexpected SPW: {spw}"

    def test_classifier_trains_without_error(self, clean_df):
        X = clean_df.drop(columns=["binary_label"]).values
        y = clean_df["binary_label"].values
        spw = Counter(y)[0] / Counter(y)[1]

        clf = xgb.XGBClassifier(
            n_estimators=10,
            max_depth=3,
            learning_rate=0.1,
            reg_lambda=1.5,
            scale_pos_weight=spw,
            random_state=42,
            device="cpu",
        )
        clf.fit(X, y)
        preds = clf.predict(X)
        assert len(preds) == len(y)

    def test_predict_proba_shape(self, clean_df):
        X = clean_df.drop(columns=["binary_label"]).values
        y = clean_df["binary_label"].values

        clf = xgb.XGBClassifier(n_estimators=5, device="cpu", random_state=42)
        clf.fit(X, y)
        proba = clf.predict_proba(X)
        assert proba.shape == (len(X), 2)

    def test_predictions_are_binary(self, clean_df):
        X = clean_df.drop(columns=["binary_label"]).values
        y = clean_df["binary_label"].values

        clf = xgb.XGBClassifier(n_estimators=5, device="cpu", random_state=42)
        clf.fit(X, y)
        preds = clf.predict(X)
        assert set(preds.tolist()).issubset({0, 1})

    def test_attack_recall_above_threshold(self, clean_df):
        """With SPW set correctly, recall on the minority class should be > 0."""
        from sklearn.metrics import recall_score

        X = clean_df.drop(columns=["binary_label"]).values
        y = clean_df["binary_label"].values
        spw = Counter(y)[0] / Counter(y)[1]

        clf = xgb.XGBClassifier(
            n_estimators=20, scale_pos_weight=spw,
            device="cpu", random_state=42,
        )
        clf.fit(X, y)
        preds = clf.predict(X)
        recall = recall_score(y, preds)
        assert recall > 0.0, "Model predicts no attacks — SPW or training issue"


# ═══════════════════════════════════════════════════════════════════
# API schema tests (no running server required)
# ═══════════════════════════════════════════════════════════════════
class TestAPISchemas:

    def test_traffic_sample_accepts_list_of_floats(self):
        sample = TrafficSample(features=[0.5] * 77)
        assert len(sample.features) == 77

    def test_prediction_response_valid_label(self):
        for label in ("ATTACK", "BENIGN"):
            resp = PredictionResponse(label=label, probability=0.8, latency_ms=1.2)
            assert resp.label == label

    def test_prediction_response_probability_range(self):
        resp = PredictionResponse(label="ATTACK", probability=0.95, latency_ms=0.5)
        assert 0.0 <= resp.probability <= 1.0

    def test_batch_request_contains_samples(self):
        req = BatchRequest(
            samples=[TrafficSample(features=[float(i)] * 77) for i in range(5)]
        )
        assert len(req.samples) == 5
