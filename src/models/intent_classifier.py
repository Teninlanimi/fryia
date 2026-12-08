"""ML models for calibrated SEO search intent classification."""

from __future__ import annotations

from typing import Iterable

import numpy as np
from catboost import CatBoostClassifier
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from src.config import RANDOM_SEED
from src.features.intent_features import QueryStructureTransformer, build_query_vectorizer


def build_logreg_intent_pipeline(c: float = 2.5) -> Pipeline:
    """Word+Char TF-IDF + scaled structural features with balanced Logistic Regression."""
    return Pipeline(
        steps=[
            ("features", build_query_vectorizer()),
            (
                "clf",
                LogisticRegression(
                    C=c,
                    max_iter=2000,
                    class_weight="balanced",
                    random_state=RANDOM_SEED,
                ),
            ),
        ]
    )


def build_calibrated_svc_intent_pipeline(c: float = 0.8) -> Pipeline:
    """TF-IDF + Calibrated LinearSVC returning calibrated intent probabilities."""
    base_svc = LinearSVC(
        C=c,
        class_weight="balanced",
        random_state=RANDOM_SEED,
        max_iter=4000,
    )
    return Pipeline(
        steps=[
            ("features", build_query_vectorizer()),
            (
                "clf",
                CalibratedClassifierCV(
                    estimator=base_svc,
                    method="sigmoid",
                    cv=3,
                ),
            ),
        ]
    )


class CatBoostIntentClassifier(BaseEstimator, ClassifierMixin):
    """CatBoost classifier over SVD-compressed TF-IDF + query structure features."""

    def __init__(
        self,
        n_components: int = 40,
        iterations: int = 300,
        depth: int = 4,
        learning_rate: float = 0.06,
        random_state: int = RANDOM_SEED,
    ) -> None:
        self.n_components = n_components
        self.iterations = iterations
        self.depth = depth
        self.learning_rate = learning_rate
        self.random_state = random_state

    def fit(self, X: Iterable[str], y: Iterable[str]) -> "CatBoostIntentClassifier":
        queries = list(X)
        y_arr = np.asarray(list(y))
        self.classes_ = np.unique(y_arr)

        self.tfidf_ = build_query_vectorizer()
        # Separate SVD on TF-IDF part only while preserving explicit structural features
        tfidf_only = self.tfidf_.transformer_list[:2]
        from sklearn.pipeline import FeatureUnion

        self.text_union_ = FeatureUnion(tfidf_only)
        self.struct_ = QueryStructureTransformer()

        X_text = self.text_union_.fit_transform(queries)
        n_comp = max(2, min(self.n_components, X_text.shape[1] - 1, X_text.shape[0] - 1))
        self.svd_ = TruncatedSVD(n_components=n_comp, random_state=self.random_state)
        X_svd = self.svd_.fit_transform(X_text)
        X_struct = self.struct_.fit_transform(queries)
        X_mat = np.hstack([X_svd, X_struct])

        self.model_ = CatBoostClassifier(
            iterations=self.iterations,
            depth=self.depth,
            learning_rate=self.learning_rate,
            auto_class_weights="Balanced",
            random_seed=self.random_state,
            verbose=0,
        )
        self.model_.fit(X_mat, y_arr)
        self.classes_ = np.asarray(self.model_.classes_)
        return self

    def _transform(self, X: Iterable[str]) -> np.ndarray:
        queries = list(X)
        X_text = self.text_union_.transform(queries)
        X_svd = self.svd_.transform(X_text)
        X_struct = self.struct_.transform(queries)
        return np.hstack([X_svd, X_struct])

    def predict_proba(self, X: Iterable[str]) -> np.ndarray:
        return self.model_.predict_proba(self._transform(X))

    def predict(self, X: Iterable[str]) -> np.ndarray:
        preds = self.model_.predict(self._transform(X))
        return np.asarray(preds).ravel()
