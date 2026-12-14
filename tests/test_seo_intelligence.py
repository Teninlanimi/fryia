"""Tests for interpretable query clustering and cNGN opportunity scoring."""
from __future__ import annotations

from src.seo_intelligence import analyse_queries, cluster_queries, score_opportunity


SAMPLE = [
    "what is usdc reserve attestation",
    "usdc vs pyusd enterprise settlement fees",
    "integrate usdc payout api",
    "circle developer console",
    "mica stablecoin capital adequacy rules",
    "best kyb verification software for fintech",
    "convert eurc to usd corporate treasury",
    "stripe dashboard login",
    "fednow vs stablecoins for instant b2b payouts",
    "buy usdc with ach zero fee",
]


def test_topic_anchors_group_related_queries_without_forcing_unrelated_ones():
    labels, summaries = cluster_queries(SAMPLE, threshold=0.28)
    by_query = {query: labels[idx] for idx, query in enumerate(SAMPLE)}
    assert by_query[SAMPLE[0]] == by_query[SAMPLE[4]]  # reserves / regulation
    assert by_query[SAMPLE[1]] == by_query[SAMPLE[8]]  # enterprise settlement
    assert by_query[SAMPLE[2]] == by_query[SAMPLE[3]]  # developer integration
    assert by_query[SAMPLE[5]] != by_query[SAMPLE[7]]  # KYB vs login navigation
    assert len(summaries) < len(SAMPLE)
    assert all(item["query_count"] >= 1 for item in summaries)


def test_unrelated_queries_remain_singletons_when_no_topic_or_lexical_match():
    labels, summaries = cluster_queries(
        ["stripe dashboard login", "best KYB verification software", "EURC treasury conversion"],
        threshold=0.65,
    )
    assert len(set(labels)) == 3
    assert all(item["singleton"] for item in summaries)

    _, generic_summaries = cluster_queries(
        ["fintech industry outlook", "digital banking market size"],
        threshold=0.28,
    )
    assert len(generic_summaries) == 2


def test_opportunity_score_does_not_invent_missing_visibility_evidence():
    result = score_opportunity("usdc vs pyusd enterprise settlement fees", "commercial")
    assert result["score_status"] == "provisional_query_only"
    assert result["score_components"]["visibility_gap"] is None
    assert "visibility_gap" in result["missing_components"]
    assert "no search volume" in result["evidence_quality_note"].lower()
    assert result["cngn_relevance"] == "Transferable"


def test_supplied_visibility_gap_is_used_and_explained():
    result = score_opportunity(
        "what is cNGN reserve attestation", "informational", visibility_gap_score=80
    )
    assert result["score_components"]["visibility_gap"] == 80
    assert result["cngn_relevance"] == "Direct"
    assert result["market"] == "Nigeria"


def test_analysis_separates_predicted_confidence_from_accuracy():
    predictions = [
        {"query": q, "predicted_intent": "informational", "confidence": 0.95,
         "probabilities": {"informational": 0.95}}
        for q in SAMPLE
    ]
    result = analyse_queries(SAMPLE, predictions)
    assert result["average_predicted_confidence"] == 0.95
    assert "not accuracy" in result["confidence_explanation"].lower()
    assert result["count"] == len(SAMPLE)
    assert len(result["results"]) == len(SAMPLE)
