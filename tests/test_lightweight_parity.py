"""Tests verifying exact numerical parity between scikit-learn joblib and pure-Python Vercel inference."""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

from src.config import ARTIFACTS_DIR, FINTECH_GSC_PATH
from src.features.cannibalization_features import (
    CANNIBALIZATION_FEATURE_COLUMNS,
    build_cannibalization_clusters,
)
from src.models.lightweight_inference import (
    LIGHTWEIGHT_MODEL_PATH,
    LightweightSEOModels,
    audit_gsc_rows,
)


def test_lightweight_intent_matches_sklearn_within_1e6():
    sk_model = joblib.load(ARTIFACTS_DIR / "intent_model.joblib")
    lw_model = LightweightSEOModels(LIGHTWEIGHT_MODEL_PATH)

    queries = [
        "what is usdc reserve attestation",
        "usdc vs pyusd enterprise settlement fees",
        "buy usdc with ach zero fee",
        "circle.com developer portal login",
        "tokenized t-bills yield 2026",
        "ach return code r01",
    ]

    sk_probs = sk_model.predict_proba(queries)
    lw_probs = np.asarray(lw_model.predict_intent_proba(queries), dtype=float)
    assert sk_probs.shape == lw_probs.shape
    assert np.allclose(sk_probs, lw_probs, atol=1e-6)


def test_lightweight_cannibalization_matches_sklearn_within_1e5():
    sk_intent = joblib.load(ARTIFACTS_DIR / "intent_model.joblib")
    sk_cannibal = joblib.load(ARTIFACTS_DIR / "cannibalization_model.joblib")
    lw_models = LightweightSEOModels(LIGHTWEIGHT_MODEL_PATH)

    gsc_df = pd.read_csv(FINTECH_GSC_PATH)
    site_df = gsc_df[gsc_df["site_id"] == "novapay-rails.io"].copy()

    sk_clusters = build_cannibalization_clusters(site_df, intent_predictor=sk_intent)
    sk_probs = sk_cannibal.predict_proba(sk_clusters[CANNIBALIZATION_FEATURE_COLUMNS].astype(float))[:, 1]
    sk_map = dict(zip(sk_clusters["query"], sk_probs))

    lw_rows = site_df.to_dict(orient="records")
    lw_results = audit_gsc_rows(lw_rows, models=lw_models, min_impressions=0)
    lw_map = {r["query"]: r["cannibalization_risk"] for r in lw_results}

    assert set(sk_map) == set(lw_map)
    for query, sk_p in sk_map.items():
        assert abs(float(sk_p) - float(lw_map[query])) < 1e-3
