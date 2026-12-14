"""Smoke tests for both the Flask web/Vercel app and the Streamlit app."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from app import app as flask_app

STREAMLIT_PATH = str(Path(__file__).resolve().parent.parent / "streamlit_app.py")


def test_streamlit_app_renders_without_exceptions():
    at = AppTest.from_file(STREAMLIT_PATH, default_timeout=20)
    at.run()
    assert not at.exception
    assert len(at.tabs) == 5
    assert len(at.dataframe) >= 2


def test_flask_app_routes_and_apis():
    client = flask_app.test_client()

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.get_json()["status"] == "ok"

    home_resp = client.get("/")
    assert home_resp.status_code == 200
    assert b"Fryia" in home_resp.data
    assert b"4. cNGN Search Evidence" in home_resp.data
    assert b"5. Conversion Measurement" in home_resp.data
    assert b"6. Retention Demo" in home_resp.data

    intent_resp = client.post(
        "/api/intent",
        json={"queries": ["what is usdc", "buy usdc zero fee", "circle developer docs"]},
    )
    assert intent_resp.status_code == 200
    payload = intent_resp.get_json()
    assert payload["count"] == 3
    assert [r["predicted_intent"] for r in payload["results"]] == [
        "informational",
        "transactional",
        "navigational",
    ]
    assert "not accuracy" in payload["confidence_explanation"].lower()
    assert len(payload["cluster_summaries"]) >= 1
    assert all("opportunity_score" in row for row in payload["results"])
    assert all(row["score_components"]["visibility_gap"] is None for row in payload["results"])

    evidence_resp = client.post(
        "/api/intent",
        json={
            "queries": ["what is cNGN reserve attestation"],
            "visibility_gap_by_query": {"what is cNGN reserve attestation": 85},
        },
    )
    assert evidence_resp.status_code == 200
    evidence_row = evidence_resp.get_json()["results"][0]
    assert evidence_row["score_components"]["visibility_gap"] == 85.0

    invalid_gap_resp = client.post(
        "/api/intent",
        json={"queries": ["what is cNGN"], "visibility_gap_by_query": {"what is cNGN": 120}},
    )
    assert invalid_gap_resp.status_code == 400

    cannibal_resp = client.post(
        "/api/cannibalization",
        json={"site_id": "novapay-rails.io", "min_impressions": 50},
    )
    assert cannibal_resp.status_code == 200
    c_payload = cannibal_resp.get_json()
    assert c_payload["clusters"] >= 10
    assert c_payload["flagged_cannibalized"] >= 1


def test_nigeria_market_intelligence_api_returns_committed_evidence():
    client = flask_app.test_client()
    response = client.get("/api/nigeria")
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["search_total"] == 25
    assert payload["ai_total"] == 10
    assert len(payload["opportunities"]) == 6
    assert payload["snapshot"]["as_of"] == "10 December 2026"
    assert payload["limitations"]


def test_synthetic_retention_demo_api_is_explicitly_labelled():
    client = flask_app.test_client()
    response = client.get("/api/retention-demo")
    assert response.status_code == 200
    payload = response.get_json()
    assert payload["data_status"] == "synthetic_demo_only"
    assert payload["user_count"] == 600
    assert "fictional" in payload["disclaimer"]
    assert len(payload["cohorts"]) > 0
    assert sum(segment["users"] for segment in payload["risk_segments"]) == 600
