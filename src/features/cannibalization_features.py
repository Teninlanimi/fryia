"""Cluster-level feature engineering for GSC keyword cannibalization & query-page matching."""

from __future__ import annotations

import math
import re
from urllib.parse import urlparse

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.config import INTENT_TO_PAGE_TYPES
from src.data.gsc_loader import extract_url_slug_text, infer_page_type_from_url

REGION_PREFIXES = {"us", "uk", "eu", "ca", "au", "de", "fr", "ng", "sg", "global", "en"}

CANNIBALIZATION_FEATURE_COLUMNS: list[str] = [
    "n_urls",
    "log_impressions",
    "log_clicks",
    "cluster_ctr",
    "ctr_vs_expected_ratio",
    "top_url_impression_share",
    "second_url_impression_share",
    "hhi",
    "normalized_entropy",
    "top_url_position",
    "second_url_position",
    "position_gap",
    "impr_weighted_position",
    "avg_query_slug_jaccard",
    "top_two_page_similarity",
    "regional_path_collision",
    "top_url_intent_mismatch",
    "intent_mismatch_fraction",
    "money_vs_editorial_collision",
    "same_page_type_collision",
]


def _tokenize(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", str(text).lower()))


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _pair_tfidf_similarity(text_a: str, text_b: str) -> float:
    if not text_a.strip() or not text_b.strip():
        return 0.0
    try:
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
        mat = vec.fit_transform([text_a, text_b])
        return float(cosine_similarity(mat[0:1], mat[1:2])[0, 0])
    except ValueError:
        return 0.0


def _normalized_slug_without_region(url: str) -> tuple[str, bool]:
    parts = [p for p in urlparse(str(url)).path.lower().strip("/").split("/") if p]
    if parts and parts[0] in REGION_PREFIXES:
        return "/".join(parts[1:]), True
    return "/".join(parts), False


def build_cannibalization_clusters(
    gsc_df: pd.DataFrame,
    intent_predictor: object | None = None,
) -> pd.DataFrame:
    """Aggregate GSC query-page rows into (site_id, query) audit clusters.

    If `intent_predictor` is provided (any estimator with `.predict(queries)`),
    query intent is predicted directly from query text instead of trusting any
    ground-truth label column, preventing label leakage during evaluation/inference.
    """
    df = gsc_df.copy()
    if "site_id" not in df.columns:
        df["site_id"] = df["page"].map(lambda u: urlparse(str(u)).netloc.lower() or "site")
    if "page_type" not in df.columns:
        df["page_type"] = df["page"].map(infer_page_type_from_url)
    if "page_title" not in df.columns:
        df["page_title"] = df["page"].map(extract_url_slug_text)

    unique_queries = df["query"].astype(str).unique().tolist()
    if intent_predictor is not None and unique_queries:
        preds = intent_predictor.predict(unique_queries)
        intent_map = dict(zip(unique_queries, [str(p) for p in preds]))
        df["predicted_intent"] = df["query"].map(intent_map)
    elif "query_intent" in df.columns:
        df["predicted_intent"] = df["query_intent"].astype(str)
    else:
        df["predicted_intent"] = "informational"

    cluster_rows: list[dict[str, object]] = []
    grouped = df.groupby(["site_id", "query"], sort=False)

    for (site_id, query), grp in grouped:
        grp_sorted = grp.sort_values(["impressions", "clicks"], ascending=[False, False]).reset_index(
            drop=True
        )
        n_urls = int(grp_sorted["page"].nunique())
        total_impr = float(grp_sorted["impressions"].sum())
        total_clicks = float(grp_sorted["clicks"].sum())
        cluster_ctr = (total_clicks / total_impr) if total_impr > 0 else 0.0

        shares = (
            grp_sorted["impressions"].to_numpy(dtype=float) / total_impr
            if total_impr > 0
            else np.full(len(grp_sorted), 1.0 / len(grp_sorted))
        )
        top_share = float(shares[0])
        second_share = float(shares[1]) if len(shares) > 1 else 0.0
        hhi = float(np.sum(shares**2))
        if n_urls > 1:
            entropy = float(-np.sum([s * math.log(max(s, 1e-12)) for s in shares]))
            norm_entropy = entropy / math.log(n_urls)
        else:
            norm_entropy = 0.0

        positions = grp_sorted["position"].to_numpy(dtype=float)
        top_pos = float(positions[0])
        second_pos = float(positions[1]) if len(positions) > 1 else 50.0
        pos_gap = abs(second_pos - top_pos) if len(positions) > 1 else 50.0
        weighted_pos = float(np.sum(shares * positions))
        expected_ctr = 0.28 / (max(weighted_pos, 1.0) ** 0.72)
        ctr_ratio = float(np.clip(cluster_ctr / max(expected_ctr, 1e-4), 0.0, 3.0))

        q_tokens = _tokenize(str(query))
        page_texts = [
            f"{extract_url_slug_text(row.page)} {row.page_title}"
            for row in grp_sorted.itertuples(index=False)
        ]
        jaccards = [_jaccard(q_tokens, _tokenize(pt)) for pt in page_texts]
        avg_q_slug_jaccard = float(np.mean(jaccards)) if jaccards else 0.0
        top_two_sim = (
            _pair_tfidf_similarity(page_texts[0], page_texts[1]) if len(page_texts) > 1 else 0.0
        )

        # Check regional duplicate pattern (/uk/slug vs /eu/slug vs /slug)
        norm_slugs = [_normalized_slug_without_region(u) for u in grp_sorted["page"].tolist()]
        base_slugs = [s for s, _ in norm_slugs if s]
        has_region_prefix = any(flag for _, flag in norm_slugs)
        regional_collision = 1.0 if (n_urls > 1 and has_region_prefix and len(set(base_slugs)) == 1) else 0.0

        pred_intent = str(grp_sorted["predicted_intent"].iloc[0])
        allowed_types = INTENT_TO_PAGE_TYPES.get(pred_intent, {"blog", "product", "docs"})
        page_types = grp_sorted["page_type"].astype(str).tolist()
        top_mismatch = 1.0 if page_types[0] not in allowed_types else 0.0
        mismatch_frac = float(np.mean([1.0 if pt not in allowed_types else 0.0 for pt in page_types]))

        has_money = any(pt in {"product", "pricing", "signup", "comparison"} for pt in page_types)
        has_editorial = any(pt in {"blog", "glossary"} for pt in page_types)
        money_vs_editorial = 1.0 if (n_urls > 1 and has_money and has_editorial) else 0.0
        same_type_collision = 1.0 if (n_urls > 1 and len(page_types) > len(set(page_types))) else 0.0

        top_url = str(grp_sorted["page"].iloc[0])
        runner_up_url = str(grp_sorted["page"].iloc[1]) if len(grp_sorted) > 1 else ""

        row: dict[str, object] = {
            "site_id": site_id,
            "query": query,
            "predicted_intent": pred_intent,
            "top_url": top_url,
            "runner_up_url": runner_up_url,
            "top_page_type": page_types[0],
            "competing_urls": " | ".join(grp_sorted["page"].tolist()),
            "total_impressions": int(round(total_impr)),
            "total_clicks": int(round(total_clicks)),
            "n_urls": float(n_urls),
            "log_impressions": float(np.log1p(total_impr)),
            "log_clicks": float(np.log1p(total_clicks)),
            "cluster_ctr": float(cluster_ctr),
            "ctr_vs_expected_ratio": ctr_ratio,
            "top_url_impression_share": top_share,
            "second_url_impression_share": second_share,
            "hhi": hhi,
            "normalized_entropy": float(norm_entropy),
            "top_url_position": top_pos,
            "second_url_position": second_pos,
            "position_gap": float(pos_gap),
            "impr_weighted_position": weighted_pos,
            "avg_query_slug_jaccard": avg_q_slug_jaccard,
            "top_two_page_similarity": top_two_sim,
            "regional_path_collision": regional_collision,
            "top_url_intent_mismatch": top_mismatch,
            "intent_mismatch_fraction": mismatch_frac,
            "money_vs_editorial_collision": money_vs_editorial,
            "same_page_type_collision": same_type_collision,
        }

        if "is_cannibalized" in grp_sorted.columns:
            row["is_cannibalized"] = int(grp_sorted["is_cannibalized"].max())
        if "cannibalization_type" in grp_sorted.columns:
            row["cannibalization_type"] = str(grp_sorted["cannibalization_type"].iloc[0])
        if "recommended_action" in grp_sorted.columns:
            row["recommended_action"] = str(grp_sorted["recommended_action"].iloc[0])

        cluster_rows.append(row)

    return pd.DataFrame(cluster_rows)
