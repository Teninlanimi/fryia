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
    assert len(at.tabs) == 4
    assert len(at.dataframe) >= 2


def test_flask_app_routes_and_apis():
    client = flask_app.test_client()

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.get_json()["status"] == "ok"

    home_resp = client.get("/")
    assert home_resp.status_code == 200
    assert b"Fryia" in home_resp.data
    assert b"4. Nigeria Market Intelligence" in home_resp.data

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
