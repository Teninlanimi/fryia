"""Honest baselines for SEO search intent classification."""

from __future__ import annotations

from typing import Iterable

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

from src.features.intent_features import (
    COMMERCIAL_CUES,
    INFO_CUES,
    NAV_CUES,
    TRANSACTIONAL_CUES,
    WH_PREFIXES,
    _count_phrase_hits,
)


class MajorityIntentBaseline(BaseEstimator, ClassifierMixin):
    """Predicts the most frequent training intent class with empirical priors."""

    def fit(self, X: Iterable[str], y: Iterable[str]) -> "MajorityIntentBaseline":
        y_arr = np.asarray(list(y))
        classes, counts = np.unique(y_arr, return_counts=True)
        self.classes_ = classes
        self.priors_ = counts / counts.sum()
        self.majority_class_ = classes[int(np.argmax(counts))]
        return self

    def predict_proba(self, X: Iterable[str]) -> np.ndarray:
        n = len(list(X))
        return np.tile(self.priors_, (n, 1))

    def predict(self, X: Iterable[str]) -> np.ndarray:
        n = len(list(X))
        return np.full(n, self.majority_class_, dtype=object)


class LexiconRuleIntentClassifier(BaseEstimator, ClassifierMixin):
    """Transparent SEO heuristic baseline using intent cue lexicons.

    Useful both as an interpretable benchmark and to quantify how much genuine lift
    ML adds over hand-crafted keyword rules.
    """

    def __init__(self, broder_mode: bool = False) -> None:
        self.broder_mode = broder_mode

    def fit(self, X: Iterable[str], y: Iterable[str]) -> "LexiconRuleIntentClassifier":
        y_arr = np.asarray(list(y))
        self.classes_ = np.unique(y_arr)
        return self

    def _score_query(self, query: str) -> dict[str, float]:
        q = str(query or "").strip().lower()
        tokens = q.split()
        starts_wh = 1.0 if (tokens and tokens[0] in WH_PREFIXES) else 0.0
        has_dot = 1.0 if ("." in q and not q.replace(".", "").isdigit()) else 0.0

        info_score = 0.25 + 1.5 * starts_wh + 1.2 * _count_phrase_hits(q, INFO_CUES)
        comm_score = 1.4 * _count_phrase_hits(q, COMMERCIAL_CUES)
        trans_score = 1.3 * _count_phrase_hits(q, TRANSACTIONAL_CUES)
        nav_score = 1.4 * _count_phrase_hits(q, NAV_CUES) + 1.2 * has_dot

        if self.broder_mode or "commercial" not in set(self.classes_):
            scores = {
                "informational": info_score + 0.6 * comm_score,
                "transactional": trans_score,
                "navigational": nav_score,
            }
        else:
            scores = {
                "informational": info_score,
                "commercial": comm_score,
                "transactional": trans_score,
                "navigational": nav_score,
            }
        return {cls: float(scores.get(cls, 0.01)) for cls in self.classes_}

    def predict_proba(self, X: Iterable[str]) -> np.ndarray:
        probs: list[np.ndarray] = []
        for q in X:
            s = self._score_query(q)
            vec = np.asarray([s[c] for c in self.classes_], dtype=float)
            exp_vec = np.exp(vec - np.max(vec))
            probs.append(exp_vec / exp_vec.sum())
        return np.vstack(probs)

    def predict(self, X: Iterable[str]) -> np.ndarray:
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]
