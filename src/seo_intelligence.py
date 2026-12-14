"""Query clustering and explainable cNGN opportunity intelligence.

Pure-Python implementation shared by the Flask/Vercel and Streamlit interfaces.
Opportunity scores are provisional heuristics; missing GSC evidence is never imputed.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from typing import Any

TOKEN_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "by", "for", "from", "how", "in",
    "is", "of", "on", "or", "the", "to", "vs", "what", "with", "my",
}

# Explicit topic rules provide interpretable semantic anchors for short query sets.
TOPIC_RULES = [
    ("stablecoin_assurance", "Stablecoin reserves & regulation",
     {"reserve", "reserves", "attestation", "backed", "transparency", "mica",
      "capital", "adequacy", "regulation", "regulatory", "redemption"}),
    ("developer_integration", "Developer APIs & integration",
     {"integrate", "integration", "api", "developer", "developers", "console",
      "sdk", "documentation", "webhook", "webhooks"}),
    ("enterprise_settlement", "Enterprise payments & settlement",
     {"enterprise", "settlement", "settlements", "fednow", "instant", "b2b",
      "payout", "payouts", "payment", "payments", "merchant"}),
    ("fintech_compliance", "Fintech onboarding & KYB",
     {"kyb", "kyc", "aml", "verification", "compliance", "onboarding", "identity"}),
    ("treasury_fx", "Corporate treasury & FX",
     {"eurc", "treasury", "corporate", "fx", "convert", "conversion", "foreign",
      "exchange", "usd", "currency"}),
    ("stablecoin_onramp", "Stablecoin purchase & on-ramp",
     {"buy", "purchase", "ach", "onramp", "on-ramp", "fund", "funding", "zero", "fee"}),
    ("brand_navigation", "Branded platform navigation",
     {"stripe", "login", "signin", "dashboard", "portal", "circle"}),
]

INTENT_VALUE = {
    "informational": 60.0, "commercial": 90.0,
    "transactional": 95.0, "navigational": 20.0,
}
COMMERCIAL_VALUE = {
    "informational": 45.0, "commercial": 95.0,
    "transactional": 85.0, "navigational": 15.0,
}
WEIGHTS = {
    "intent_value": 0.30,
    "cngn_relevance": 0.25,
    "visibility_gap": 0.20,
    "commercial_relevance": 0.15,
    "evidence_quality": 0.10,
}


def _tokens(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(str(text).lower()) if t not in STOPWORDS]


def _topic(query: str) -> tuple[str, str]:
    words = set(_tokens(query))
    for key, label, cues in TOPIC_RULES:
        if words & cues:
            return key, label
    return "general_fintech", "General stablecoin & fintech"


def _vectorize(queries: list[str]) -> list[dict[str, float]]:
    """Corpus TF-IDF over word unigrams/bigrams and padded character 3-5 grams."""
    docs: list[Counter[str]] = []
    for query in queries:
        words = _tokens(query)
        grams = [f"w:{w}" for w in words]
        grams += [f"b:{words[i]}_{words[i + 1]}" for i in range(len(words) - 1)]
        for word in words:
            padded = f" {word} "
            grams.extend(f"c:{padded[i:i+n]}" for n in (3, 4, 5)
                         for i in range(max(0, len(padded) - n + 1)))
        docs.append(Counter(grams))
    df = Counter(term for doc in docs for term in doc)
    n_docs = max(len(docs), 1)
    vectors: list[dict[str, float]] = []
    for doc in docs:
        weighted = {term: (1.0 + math.log(count)) *
                    (math.log((1 + n_docs) / (1 + df[term])) + 1.0)
                    for term, count in doc.items()}
        norm = math.sqrt(sum(value * value for value in weighted.values()))
        vectors.append({term: value / norm for term, value in weighted.items()} if norm else {})
    return vectors


def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
    if len(a) > len(b):
        a, b = b, a
    return sum(value * b.get(term, 0.0) for term, value in a.items())


def cluster_queries(queries: list[str], threshold: float = 0.28) -> tuple[list[int], list[dict[str, Any]]]:
    """Greedy average-link clustering with topic anchors and no forced singleton merges.

    Topic rules intentionally group known related concepts in small batches; otherwise
    TF-IDF similarity is used. A query joins a cluster only when its average similarity
    to that cluster meets the selected threshold, preventing single-link chaining.
    """
    if not queries:
        return [], []
    threshold = min(max(float(threshold), 0.10), 0.80)
    vectors = _vectorize(queries)
    topics = [_topic(q) for q in queries]
    clusters: list[list[int]] = []
    for idx in range(len(queries)):
        best_cluster = None
        best_score = -1.0
        for c_idx, members in enumerate(clusters):
            same_topic = (
                topics[idx][0] == topics[members[0]][0]
                and topics[idx][0] != "general_fintech"
            )
            similarities = [_cosine(vectors[idx], vectors[m]) for m in members]
            lexical = sum(similarities) / len(similarities)
            score = max(lexical, 0.82 if same_topic else 0.0)
            if score >= threshold and score > best_score:
                best_cluster, best_score = c_idx, score
        if best_cluster is None:
            clusters.append([idx])
        else:
            clusters[best_cluster].append(idx)

    labels = [0] * len(queries)
    summaries: list[dict[str, Any]] = []
    for cluster_id, members in enumerate(clusters):
        for member in members:
            labels[member] = cluster_id
        member_topic_keys = {topics[m][0] for m in members}
        if len(member_topic_keys) == 1:
            topic_key, topic_label = topics[members[0]]
        else:
            topic_key, topic_label = "lexical_similarity", "Lexically related queries"
        pair_scores = [
            _cosine(vectors[members[i]], vectors[members[j]])
            for i in range(len(members)) for j in range(i + 1, len(members))
        ]
        coherence = round(sum(pair_scores) / len(pair_scores), 3) if pair_scores else None
        summaries.append({
            "topic_cluster": f"Cluster {cluster_id + 1}",
            "topic": topic_label,
            "topic_key": topic_key,
            "query_count": len(members),
            "queries": [queries[m] for m in members],
            "average_pairwise_similarity": coherence,
            "singleton": len(members) == 1,
        })
    return labels, summaries


def _entity(query: str) -> str:
    q = query.lower()
    matches = [
        entity.upper()
        for entity in ("usdc", "usdt", "eurc", "pyusd", "circle", "fednow", "mica",
                       "kyb", "stripe", "ach", "cngn")
        if re.search(rf"\b{re.escape(entity)}\b", q)
    ]
    return ", ".join(matches) if matches else "General fintech"


def _relevance(query: str, topic_key: str) -> tuple[str, float, str]:
    q = query.lower()
    if any(term in q for term in ("cngn", "naira", "nigeria", "nigerian")):
        return "Direct", 100.0, "The query explicitly concerns cNGN or its Nigerian market."
    if topic_key in {"enterprise_settlement", "developer_integration", "stablecoin_assurance",
                     "treasury_fx", "fintech_compliance"}:
        return "Transferable", 75.0, "The need is relevant to stablecoin trust, business payments, integration or operations; cNGN fit must be verified."
    if topic_key == "stablecoin_onramp":
        return "Adjacent", 55.0, "The query concerns stablecoin acquisition; local cNGN availability and route economics are not established."
    if topic_key == "brand_navigation":
        return "Low", 15.0, "Branded login/navigation intent is unlikely to create cNGN discovery demand."
    return "Indirect", 35.0, "General fintech interest with no demonstrated cNGN use case."


def _recommendation(intent: str, topic_key: str, relevance: str) -> tuple[str, str, str]:
    if relevance == "Low":
        return ("Exclude from core cNGN SEO; retain only for competitor navigation monitoring.",
                "Competitor monitoring", "Low priority")
    if topic_key == "stablecoin_assurance":
        return ("Publish an evidence-led reserves, backing, redemption and regulatory explainer; cite dated primary documents.",
                "How cNGN backing and reserve attestations work", "Awareness")
    if topic_key == "enterprise_settlement":
        return ("Create a qualified B2B settlement comparison covering supported networks, fees, liquidity, reconciliation and compliance.",
                "Stablecoin settlement for Nigerian businesses: capabilities and trade-offs", "Consideration")
    if topic_key == "developer_integration":
        return ("Improve API quickstarts, supported-network tables, code samples, webhook guidance and sandbox onboarding.",
                "Integrating cNGN payments: API guide for developers", "Conversion")
    if topic_key == "fintech_compliance":
        return ("Publish a practical merchant KYB and stablecoin compliance guide without implying authorisation.",
                "KYB and stablecoin payment compliance for Nigerian fintechs", "Consideration")
    if topic_key == "treasury_fx":
        return ("Explain treasury use cases and conversion paths; compare executable, time-matched fees before making cost claims.",
                "Naira stablecoins for corporate treasury: conversion and settlement considerations", "Consideration")
    if topic_key == "stablecoin_onramp":
        return ("Document supported purchase and funding routes, availability, fees and network constraints.",
                "How to acquire and fund cNGN in Nigeria", "Conversion")
    if intent == "navigational":
        return ("Use only as a competitor benchmark; do not target another provider's login query.",
                "Competitor monitoring", "Low priority")
    return ("Validate the audience and market before creating cNGN-specific content.",
            "Stablecoin use cases and cNGN relevance", "Awareness")


def score_opportunity(query: str, predicted_intent: str,
                      visibility_gap_score: float | None = None,
                      evidence_quality_score: float = 20.0) -> dict[str, Any]:
    """Return a transparent provisional score; unavailable GSC gap is omitted, not guessed."""
    topic_key, topic_label = _topic(query)
    relevance_label, relevance_score, relevance_reason = _relevance(query, topic_key)
    intent_score = INTENT_VALUE.get(predicted_intent, 50.0)
    commercial_score = COMMERCIAL_VALUE.get(predicted_intent, 50.0)
    components: dict[str, float | None] = {
        "intent_value": intent_score,
        "cngn_relevance": relevance_score,
        "visibility_gap": visibility_gap_score,
        "commercial_relevance": commercial_score,
        "evidence_quality": min(max(float(evidence_quality_score), 0.0), 100.0),
    }
    available_weight = sum(WEIGHTS[k] for k, value in components.items() if value is not None)
    score = sum(WEIGHTS[k] * float(value) for k, value in components.items()
                if value is not None) / available_weight if available_weight else 0.0
    recommendation, content_angle, funnel_stage = _recommendation(
        predicted_intent, topic_key, relevance_label
    )
    return {
        "market": "Nigeria" if any(t in query.lower() for t in ("nigeria", "nigerian", "naira", "cngn")) else "Global / unspecified",
        "entity": _entity(query),
        "topic": topic_label,
        "cngn_relevance": relevance_label,
        "cngn_relevance_score": relevance_score,
        "relevance_reason": relevance_reason,
        "opportunity_score": round(score, 1),
        "score_status": ("provisional_with_user_supplied_visibility_gap"
                         if visibility_gap_score is not None else "provisional_query_only"),
        "score_components": components,
        "score_weights": WEIGHTS,
        "missing_components": [k for k, value in components.items() if value is None],
        "content_opportunity": content_angle,
        "recommended_action": recommendation,
        "funnel_stage": funnel_stage,
        "evidence_quality_note": (
            "Query text plus a user-supplied visibility-gap score; its source is not independently verified."
            if visibility_gap_score is not None else
            "Query text only: no search volume, live rank, GSC gap, conversion or revenue evidence was supplied."
        ),
    }


def analyse_queries(queries: list[str], predictions: list[dict[str, Any]],
                    threshold: float = 0.28,
                    visibility_gap_by_query: dict[str, float] | None = None) -> dict[str, Any]:
    labels, cluster_summaries = cluster_queries(queries, threshold)
    rows: list[dict[str, Any]] = []
    for query, prediction, cluster_id in zip(queries, predictions, labels):
        gap_score = (visibility_gap_by_query or {}).get(query)
        opportunity = score_opportunity(
            query, str(prediction["predicted_intent"]), visibility_gap_score=gap_score
        )
        rows.append({
            **prediction,
            "topic_cluster": f"Cluster {cluster_id + 1}",
            **opportunity,
            "confidence_meaning": "Maximum predicted class probability; not measured accuracy.",
        })
    confidences = [float(row.get("confidence", 0.0)) for row in rows]
    return {
        "count": len(rows),
        "distinct_clusters": len(cluster_summaries),
        "average_predicted_confidence": round(sum(confidences) / len(confidences), 4) if confidences else 0.0,
        "confidence_explanation": "Average of each query's highest predicted class probability. It is not accuracy; accuracy requires human-labelled ground truth.",
        "clustering_method": "Topic-anchored TF-IDF word/character similarity with average-link assignment; singleton topics are retained when no related query meets the threshold.",
        "score_method": {
            "weights": WEIGHTS,
            "normalization": "Available components are reweighted to sum to 1.0 when a component is unavailable; missing evidence is never filled with an assumed value.",
            "visibility_gap_scale": "0 = no observed cNGN visibility gap; 100 = severe observed gap. Supply a dated, source-backed estimate.",
            "relevance_scale": {"Direct": 100, "Transferable": 75, "Adjacent": 55, "Indirect": 35, "Low": 15},
            "limitations": "Provisional prioritisation heuristic, not a search-volume, ranking, conversion, revenue or adoption forecast.",
        },
        "cluster_summaries": cluster_summaries,
        "results": rows,
    }
