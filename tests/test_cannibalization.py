"""Tests for GSC CSV normalization, cannibalization math, and trained artifact."""

from __future__ import annotations

import io

import joblib
import numpy as np
import pandas as pd

from src.config import ARTIFACTS_DIR
from src.data.gsc_loader import load_gsc_csv
from src.features.cannibalization_features import (
    CANNIBALIZATION_FEATURE_COLUMNS,
    build_cannibalization_clusters,
)
from src.models.cannibalization_model import recommend_seo_action


def test_gsc_loader_parses_aliases_and_percentage_ctr():
    csv_text = (
        "Top queries,URL,Clicks,Impressions,CTR,Avg position\n"
        "usdc payout api,https://example.com/blog/what-is-usdc-api,20,1000,2.0%,6.5\n"
        "usdc payout api,https://example.com/products/usdc-api,18,900,2.0%,8.2\n"
    )
    df = load_gsc_csv(io.StringIO(csv_text))
    assert list(df["query"]) == ["usdc payout api", "usdc payout api"]
    assert np.allclose(df["ctr"], [0.02, 0.02])
    assert list(df["page_type"]) == ["blog", "product"]


def test_hhi_and_entropy_on_single_vs_split_clusters():
    gsc_df = pd.DataFrame(
        [
            {
                "site_id": "test.io",
                "query": "single url query",
                "page": "https://test.io/docs/guide",
                "clicks": 100,
                "impressions": 1000,
                "ctr": 0.10,
                "position": 1.5,
            },
            {
                "site_id": "test.io",
                "query": "split url query",
                "page": "https://test.io/blog/split-url-a",
                "clicks": 20,
                "impressions": 500,
                "ctr": 0.04,
                "position": 7.0,
            },
            {
                "site_id": "test.io",
                "query": "split url query",
                "page": "https://test.io/blog/split-url-b",
                "clicks": 18,
                "impressions": 500,
                "ctr": 0.036,
                "position": 8.0,
            },
        ]
    )
    clusters = build_cannibalization_clusters(gsc_df)
    single = clusters[clusters["query"] == "single url query"].iloc[0]
    split = clusters[clusters["query"] == "split url query"].iloc[0]

    assert np.isclose(single["hhi"], 1.0)
    assert np.isclose(single["normalized_entropy"], 0.0)
    assert np.isclose(split["hhi"], 0.5)
    assert np.isclose(split["normalized_entropy"], 1.0)


def test_saved_cannibalization_artifact_distinguishes_collision_from_sitelink():
    intent_model = joblib.load(ARTIFACTS_DIR / "intent_model.joblib")
    cannibal_model = joblib.load(ARTIFACTS_DIR / "cannibalization_model.joblib")

    gsc_df = pd.DataFrame(
        [
            # Harmful intent-mismatch collision
            {
                "site_id": "demo.io",
                "query": "integrate usdc payout api",
                "page": "https://demo.io/blog/what-is-usdc-payout-api",
                "page_title": "What Is a USDC Payout API?",
                "page_type": "blog",
                "clicks": 14,
                "impressions": 1100,
                "ctr": 0.0127,
                "position": 8.2,
            },
            {
                "site_id": "demo.io",
                "query": "integrate usdc payout api",
                "page": "https://demo.io/products/usdc-payout-api",
                "page_title": "USDC Payout API Integration",
                "page_type": "product",
                "clicks": 10,
                "impressions": 950,
                "ctr": 0.0105,
                "position": 10.4,
            },
            # Benign brand sitelink pair
            {
                "site_id": "demo.io",
                "query": "demo portal login",
                "page": "https://demo.io/login",
                "page_title": "Demo Portal Login",
                "page_type": "login",
                "clicks": 420,
                "impressions": 1400,
                "ctr": 0.30,
                "position": 1.1,
            },
            {
                "site_id": "demo.io",
                "query": "demo portal login",
                "page": "https://demo.io/",
                "page_title": "Demo Stablecoin Platform",
                "page_type": "home",
                "clicks": 12,
                "impressions": 110,
                "ctr": 0.109,
                "position": 2.8,
            },
        ]
    )

    clusters = build_cannibalization_clusters(gsc_df, intent_predictor=intent_model)
    probs = cannibal_model.predict_proba(clusters[CANNIBALIZATION_FEATURE_COLUMNS])[:, 1]
    clusters["risk"] = probs

    collision_risk = float(clusters[clusters["query"] == "integrate usdc payout api"]["risk"].iloc[0])
    sitelink_risk = float(clusters[clusters["query"] == "demo portal login"]["risk"].iloc[0])
    assert collision_risk > 0.7
    assert sitelink_risk < 0.3
    action = recommend_seo_action(
        clusters[clusters["query"] == "integrate usdc payout api"].iloc[0], collision_risk
    )
    assert "De-optimize" in action or "Differentiate" in action
