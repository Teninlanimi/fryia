"""Models and honest baselines for SEO keyword cannibalization detection and prioritization."""

from __future__ import annotations

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import RANDOM_SEED
from src.features.cannibalization_features import CANNIBALIZATION_FEATURE_COLUMNS


class NaiveMultiUrlBaseline(BaseEstimator, ClassifierMixin):
    """Standard naive SEO rule: flags any query with >= 2 ranking URLs as cannibalized."""

    def fit(self, X: pd.DataFrame, y: object = None) -> "NaiveMultiUrlBaseline":
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        n_urls = X["n_urls"].to_numpy(dtype=float)
        p1 = np.where(n_urls >= 2.0, 0.85, 0.05)
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (X["n_urls"].to_numpy(dtype=float) >= 2.0).astype(int)


class HeuristicSeverityBaseline(BaseEstimator, ClassifierMixin):
    """Non-ML transparent SEO severity formula combining impression split and rank proximity."""

    def __init__(self, threshold: float = 0.42) -> None:
        self.threshold = threshold

    def fit(self, X: pd.DataFrame, y: object = None) -> "HeuristicSeverityBaseline":
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        n_urls = X["n_urls"].to_numpy(dtype=float)
        split = 1.0 - X["top_url_impression_share"].to_numpy(dtype=float)
        pos_gap = X["position_gap"].to_numpy(dtype=float)
        proximity = 1.0 / (1.0 + pos_gap / 5.0)
        raw = np.where(n_urls >= 2.0, np.clip(0.65 * split * 2.0 + 0.35 * proximity, 0.0, 0.98), 0.02)
        return np.column_stack([1.0 - raw, raw])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        p1 = self.predict_proba(X)[:, 1]
        return (p1 >= self.threshold).astype(int)


def build_cannibalization_logreg() -> Pipeline:
    """Balanced Logistic Regression over engineered GSC & query-page features."""
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    C=1.0,
                    class_weight="balanced",
                    max_iter=2000,
                    random_state=RANDOM_SEED,
                ),
            ),
        ]
    )


def build_cannibalization_catboost() -> CatBoostClassifier:
    """CatBoost classifier for non-linear interaction between split, rank gap, and intent mismatch."""
    return CatBoostClassifier(
        iterations=250,
        depth=4,
        learning_rate=0.05,
        auto_class_weights="Balanced",
        random_seed=RANDOM_SEED,
        verbose=0,
    )


def recommend_seo_action(row: pd.Series, risk_prob: float) -> str:
    """Generate a concrete, explainable SEO recommendation for a query cluster."""
    if int(row.get("n_urls", 1)) <= 1:
        return "No Action (Single Ranking URL)"
    if risk_prob < 0.45:
        if float(row.get("top_url_impression_share", 1.0)) >= 0.80:
            return "No Action (Healthy Primary Owner / Sitelinks)"
        return "Monitor (Distinct Sub-Intents or Wide Rank Gap)"

    if float(row.get("regional_path_collision", 0.0)) >= 0.5:
        return "Add Hreflang / Canonical or Consolidate Regional Pages"
    if float(row.get("top_url_intent_mismatch", 0.0)) >= 0.5:
        return "De-optimize Wrong-Intent Page & Internal Link to Target Money Page"
    if float(row.get("money_vs_editorial_collision", 0.0)) >= 0.5:
        return "Differentiate Funnel Intent (Editorial -> Product Internal Links)"
    if float(row.get("top_two_page_similarity", 0.0)) >= 0.35:
        return "Consolidate Overlapping Content & 301 Redirect Weaker URL"
    return "Re-target Anchor Text & Canonicalize Primary URL"


def extract_feature_matrix(cluster_df: pd.DataFrame) -> pd.DataFrame:
    """Select the exact ordered leakage-safe feature matrix for modeling."""
    return cluster_df[CANNIBALIZATION_FEATURE_COLUMNS].astype(float)
