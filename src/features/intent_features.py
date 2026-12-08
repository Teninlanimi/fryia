"""Query-only lexical, structural, and TF-IDF feature extractors for SEO search intent.

Strictly uses query text (never clicked URLs) so pre-publish keyword research
generalizes without post-click URL leakage.
"""

from __future__ import annotations

import re
from typing import Iterable

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import MaxAbsScaler

WH_PREFIXES = ("what", "how", "why", "who", "when", "where", "is", "are", "can", "does", "do")
INFO_CUES = ("guide", "explained", "overview", "meaning", "difference", "requirements", "rules", "what is")
COMMERCIAL_CUES = (
    "vs",
    "versus",
    "best",
    "top",
    "compare",
    "comparison",
    "alternatives",
    "pricing",
    "cost",
    "cheapest",
    "highest",
    "review",
    "providers",
    "software",
    "vendors",
)
TRANSACTIONAL_CUES = (
    "buy",
    "convert",
    "swap",
    "mint",
    "redeem",
    "open",
    "create",
    "apply",
    "enable",
    "integrate",
    "embed",
    "launch",
    "deploy",
    "stake",
    "deposit",
    "send",
    "accept",
    "book",
    "request",
    "start",
    "get",
    "download",
    "sign up",
)
NAV_CUES = (
    "login",
    "sign in",
    "portal",
    "dashboard",
    "console",
    "docs",
    "documentation",
    "api reference",
    "transparency",
    "attestation",
    "register",
    "explorer",
    "github",
    "sandbox",
    "status",
    "app",
    "terms",
    "pdf",
)
FINTECH_TOKENS = (
    "usdc",
    "usdt",
    "eurc",
    "pyusd",
    "dai",
    "rlusd",
    "usde",
    "stablecoin",
    "stablecoins",
    "ach",
    "sepa",
    "swift",
    "fednow",
    "iban",
    "mica",
    "kyb",
    "kyc",
    "aml",
    "treasury",
    "t-bill",
    "t-bills",
    "onramp",
    "offramp",
    "cctp",
    "mpc",
    "baas",
)


def _count_phrase_hits(text: str, cues: tuple[str, ...]) -> int:
    hits = 0
    for cue in cues:
        if " " in cue:
            if cue in text:
                hits += 1
        elif re.search(rf"\b{re.escape(cue)}\b", text):
            hits += 1
    return hits


class QueryStructureTransformer(BaseEstimator, TransformerMixin):
    """Extract interpretable numeric structural features from raw query strings."""

    feature_names: tuple[str, ...] = (
        "n_chars",
        "n_tokens",
        "avg_token_len",
        "starts_with_wh",
        "info_cue_hits",
        "commercial_cue_hits",
        "transactional_cue_hits",
        "nav_cue_hits",
        "has_domain_dot",
        "has_year_or_digit",
        "fintech_token_hits",
    )

    def fit(self, X: Iterable[str], y: object = None) -> "QueryStructureTransformer":
        return self

    def transform(self, X: Iterable[str]) -> np.ndarray:
        rows: list[list[float]] = []
        for raw in X:
            q = str(raw or "").strip().lower()
            tokens = q.split()
            n_tok = len(tokens)
            avg_len = (sum(len(t) for t in tokens) / n_tok) if n_tok else 0.0
            starts_wh = 1.0 if (tokens and tokens[0] in WH_PREFIXES) else 0.0
            has_dot = 1.0 if ("." in q or ".com" in q or ".io" in q or ".gov" in q) else 0.0
            has_digit = 1.0 if any(ch.isdigit() for ch in q) else 0.0
            rows.append(
                [
                    float(len(q)),
                    float(n_tok),
                    float(avg_len),
                    starts_wh,
                    float(_count_phrase_hits(q, INFO_CUES)),
                    float(_count_phrase_hits(q, COMMERCIAL_CUES)),
                    float(_count_phrase_hits(q, TRANSACTIONAL_CUES)),
                    float(_count_phrase_hits(q, NAV_CUES)),
                    has_dot,
                    has_digit,
                    float(_count_phrase_hits(q, FINTECH_TOKENS)),
                ]
            )
        return np.asarray(rows, dtype=np.float64)

    def get_feature_names_out(self, input_features: object = None) -> np.ndarray:
        return np.asarray(self.feature_names)


def build_query_vectorizer(
    max_word_features: int = 8000,
    max_char_features: int = 10000,
) -> FeatureUnion:
    """Build combined word + char-wb TF-IDF + bounded structural query feature union.

    Only the dense structural block is scaled with MaxAbsScaler so sparse TF-IDF
    n-gram weights are never distorted by inverse-variance scaling on rare tokens.
    """
    return FeatureUnion(
        transformer_list=[
            (
                "word_tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    ngram_range=(1, 2),
                    min_df=1,
                    max_features=max_word_features,
                    sublinear_tf=True,
                ),
            ),
            (
                "char_tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=2,
                    max_features=max_char_features,
                    sublinear_tf=True,
                ),
            ),
            (
                "structure",
                Pipeline(
                    steps=[
                        ("extract", QueryStructureTransformer()),
                        ("scale", MaxAbsScaler()),
                    ]
                ),
            ),
        ],
        transformer_weights={"word_tfidf": 1.0, "char_tfidf": 0.9, "structure": 1.2},
    )
