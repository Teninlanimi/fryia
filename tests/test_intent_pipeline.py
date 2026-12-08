"""Tests for ORCAS-I loader, intent baselines, and calibrated intent classifiers."""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

from src.config import ARTIFACTS_DIR, FINTECH_INTENT_PATH, ORCAS_GOLD_PATH
from src.data.orcas import load_orcas_gold
from src.models.intent_baselines import LexiconRuleIntentClassifier, MajorityIntentBaseline
from src.models.intent_classifier import CatBoostIntentClassifier, build_logreg_intent_pipeline


def test_orcas_gold_loads_without_abstain():
    df = load_orcas_gold(ORCAS_GOLD_PATH, include_abstain=False)
    assert len(df) > 500
    assert set(df["broder_intent"].unique()) == {"informational", "navigational", "transactional"}


def test_intent_models_produce_valid_probabilities():
    df = pd.read_csv(FINTECH_INTENT_PATH).head(120)
    queries = df["query"].tolist()
    labels = df["seo_intent"].tolist()

    for model in [
        MajorityIntentBaseline(),
        LexiconRuleIntentClassifier(),
        build_logreg_intent_pipeline(),
        CatBoostIntentClassifier(iterations=40),
    ]:
        model.fit(queries, labels)
        proba = model.predict_proba(queries[:10])
        assert proba.shape == (10, len(model.classes_))
        assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-5)


def test_saved_intent_artifact_sanity():
    model = joblib.load(ARTIFACTS_DIR / "intent_model.joblib")
    sample = [
        "how does usdc maintain its dollar peg",
        "usdc vs pyusd enterprise fees",
        "buy usdc with ach zero fee",
        "circle mint portal login",
    ]
    preds = model.predict(sample).tolist()
    assert preds == ["informational", "commercial", "transactional", "navigational"]
