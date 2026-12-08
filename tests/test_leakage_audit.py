"""Tests enforcing group isolation and zero leakage across CV folds and features."""

from __future__ import annotations

import pandas as pd
import pytest

from src.config import FINTECH_GSC_PATH, FINTECH_INTENT_PATH
from src.evaluation.leakage_audit import assert_zero_group_overlap
from src.features.cannibalization_features import (
    CANNIBALIZATION_FEATURE_COLUMNS,
    build_cannibalization_clusters,
)


def test_assert_zero_group_overlap_detects_leakage():
    groups = pd.Series(["usdc", "usdc", "eurc", "pyusd"])
    with pytest.raises(AssertionError, match="Leakage detected"):
        assert_zero_group_overlap(groups, pd.Index([0, 2]).to_numpy(), pd.Index([1, 3]).to_numpy())


def test_cannibalization_features_exclude_identifiers_and_labels():
    forbidden = {
        "site_id",
        "query",
        "top_url",
        "runner_up_url",
        "is_cannibalized",
        "cannibalization_type",
        "recommended_action",
        "query_intent",
    }
    assert forbidden.isdisjoint(set(CANNIBALIZATION_FEATURE_COLUMNS))


def test_fintech_intent_dataset_has_multiple_intents_per_entity_group():
    df = pd.read_csv(FINTECH_INTENT_PATH)
    intents_per_group = df.groupby("entity_group")["seo_intent"].nunique()
    assert (intents_per_group >= 3).all(), "Each entity_group must span >=3 intents to prevent leakage."


def test_gsc_cluster_builder_ignores_ground_truth_intent_when_predictor_given():
    class ConstantPredictor:
        def predict(self, queries):
            return ["transactional" for _ in queries]

    gsc_df = pd.read_csv(FINTECH_GSC_PATH).head(25)
    clusters = build_cannibalization_clusters(gsc_df, intent_predictor=ConstantPredictor())
    assert (clusters["predicted_intent"] == "transactional").all()
