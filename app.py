"""Fryia Flask web application & serverless entrypoint for Vercel deployment."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

from flask import Flask, jsonify, render_template, request

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ARTIFACTS_DIR, FINTECH_GSC_PATH
from src.retention.analytics import build_retention_summary
from src.retention.synthetic_data import generate_synthetic_users

from src.models.lightweight_inference import (
    LIGHTWEIGHT_MODEL_PATH,
    LightweightSEOModels,
    audit_gsc_rows,
    cluster_queries_pure_python,
    parse_gsc_csv_rows,

)
from src.seo_intelligence import analyse_queries

app = Flask(__name__)

NIGERIA_DATA_DIR = PROJECT_ROOT / "data" / "nigeria" / "benchmarks"
CNGN_ISSUER_SNAPSHOT = {"as_of": "10 December 2026", "circulation": "~₦4.0B", "reserves": "₦3,997,059,832.051", "holders": "16,507", "total_traded_volume": "~₦815.9B", "volume_24h": "~₦11.3B", "on_chain_transactions": "742,519", "source": "https://www.cngn.co/transparency", "caveat": "Issuer-published dashboard figures; holder addresses are not verified unique people."}

def read_nigeria_csv(filename: str) -> list[dict[str, str]]:
    path = NIGERIA_DATA_DIR / filename
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))

def build_nigeria_payload() -> dict[str, object]:
    search_rows = read_nigeria_csv("cngn_search_audit_index_2026-12-07.csv")
    ai_rows = read_nigeria_csv("cngn_ai_visibility_index_2026-12-07.csv")
    opportunities = read_nigeria_csv("nigeria_opportunity_scores_2026-12-07.csv")
    fees = read_nigeria_csv("breet_fee_observations.csv")
    gaps = sum(1 for row in search_rows if row.get("cngn_google_top10", "").lower() == "no")
    ai_gaps = sum(1 for row in ai_rows if row.get("mentions_cngn", "").lower() == "no")
    return {"snapshot": CNGN_ISSUER_SNAPSHOT, "search_rows": search_rows, "search_total": len(search_rows), "search_gaps": gaps, "search_presence": len(search_rows) - gaps, "ai_rows": ai_rows, "ai_total": len(ai_rows), "ai_mentions": len(ai_rows) - ai_gaps, "opportunities": opportunities, "fees": fees, "limitations": ["Opportunity scores are heuristics, not market-size, revenue or adoption predictions.", "No time-matched executable USDT/NGN, USDT/cNGN or cNGN/NGN quotes are available; no cheapest-route claim is made.", "Weekly wallet-funnel data was not supplied, so no adoption trend is inferred.", "Regulatory authorisation for a specific issuer or service provider must be checked directly; directory listings are not proof of authorisation."]}

@app.route("/api/retention-demo", methods=["GET"])
def api_retention_demo():
    """Return reproducible synthetic retention analytics, never real customer data."""
    rows = generate_synthetic_users(n_users=600, seed=42)
    summary = build_retention_summary(rows)
    summary["data_status"] = "synthetic_demo_only"
    summary["disclaimer"] = "All users, events and metrics are fictional demonstration data; not cNGN customer evidence."
    summary["risk_method"] = "Transparent heuristic risk bands; the offline Logistic Regression training workflow is documented separately."
    return jsonify(summary)


@app.route("/api/nigeria", methods=["GET"])
def api_nigeria():
    return jsonify(build_nigeria_payload())


SAMPLE_QUERIES = [
    "what is cNGN and how does it work",
    "how to buy cNGN in Nigeria",
    "cNGN wallet supported networks",
    "how can my business accept cNGN payments",
    "cNGN merchant payment integration",
    "is cNGN backed by naira",
    "cNGN reserve attestation report",
    "cNGN transaction fees",
    "cNGN API documentation",
    "cNGN vs USDT for naira payments",
]

_MODELS: LightweightSEOModels | None = None
_SUMMARY: dict[str, object] | None = None
_BUILTIN_GSC_ROWS: list[dict[str, object]] | None = None


def get_models() -> LightweightSEOModels:
    global _MODELS
    if _MODELS is None:
        _MODELS = LightweightSEOModels(LIGHTWEIGHT_MODEL_PATH)
    return _MODELS


def get_summary() -> dict[str, object]:
    global _SUMMARY
    if _SUMMARY is None:
        _SUMMARY = json.loads((ARTIFACTS_DIR / "evaluation_summary.json").read_text(encoding="utf-8"))
    return _SUMMARY


def get_builtin_gsc_rows() -> list[dict[str, object]]:
    global _BUILTIN_GSC_ROWS
    if _BUILTIN_GSC_ROWS is None:
        with FINTECH_GSC_PATH.open("r", encoding="utf-8") as fh:
            _BUILTIN_GSC_ROWS = [
                {
                    "site_id": row["site_id"],
                    "query": row["query"],
                    "page": row["page"],
                    "page_title": row["page_title"],
                    "page_type": row["page_type"],
                    "clicks": float(row["clicks"]),
                    "impressions": float(row["impressions"]),
                    "ctr": float(row["ctr"]),
                    "position": float(row["position"]),
                }
                for row in csv.DictReader(fh)
            ]
    return _BUILTIN_GSC_ROWS


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "service": "fryia-seo-ml"})


@app.route("/", methods=["GET"])
def index():
    summary = get_summary()
    gsc_rows = get_builtin_gsc_rows()
    sites = sorted({str(r["site_id"]) for r in gsc_rows})
    return render_template(
        "index.html",
        sample_queries="\n".join(SAMPLE_QUERIES),
        sites=sites,
        summary=summary,
        nigeria=build_nigeria_payload(),
    )


@app.route("/api/intent", methods=["POST"])
def api_intent():
    data = request.get_json(silent=True) or {}
    raw_queries = data.get("queries", [])
    if isinstance(raw_queries, str):
        queries = [q.strip() for q in raw_queries.splitlines() if q.strip()]
    elif isinstance(raw_queries, list):
        queries = [str(q).strip() for q in raw_queries if str(q).strip()]
    else:
        return jsonify({"error": "Provide `queries` as a list of strings or newline text."}), 400

    if not queries:
        return jsonify({"error": "No queries provided."}), 400

    if len(queries) > 500:
        return jsonify({"error": "Please analyse 500 queries or fewer per request."}), 400
    try:
        threshold = float(data.get("cluster_threshold", 0.28))
    except (TypeError, ValueError):
        return jsonify({"error": "cluster_threshold must be a number between 0.10 and 0.80."}), 400
    if not 0.10 <= threshold <= 0.80:
        return jsonify({"error": "cluster_threshold must be between 0.10 and 0.80."}), 400

    gap_input = data.get("visibility_gap_by_query", {})
    if not isinstance(gap_input, dict):
        return jsonify({"error": "visibility_gap_by_query must be an object mapping exact queries to 0-100 gap scores."}), 400
    try:
        gap_scores = {str(key): float(value) for key, value in gap_input.items()}
    except (TypeError, ValueError):
        return jsonify({"error": "Visibility-gap scores must be numeric values from 0 to 100."}), 400
    if any(not 0.0 <= value <= 100.0 for value in gap_scores.values()):
        return jsonify({"error": "Visibility-gap scores must be between 0 and 100."}), 400

    models = get_models()
    preds = models.predict_intent(queries)
    analysis = analyse_queries(
        queries, preds, threshold=threshold, visibility_gap_by_query=gap_scores
    )
    # Model-validation metrics remain separate from per-query confidence.
    summary = get_summary()
    analysis["evaluation_reference"] = {
        "source": "External fintech / ORCAS benchmark evaluation",
        "intent_group_cv": summary.get("fintech_intent_group_cv", []),
        "ood_stress_test": summary.get("ood_fintech_to_orcas_stress_test", {}),
        "warning": "These are held-out benchmark metrics, not accuracy on the current uploaded query batch or cNGN customer outcomes.",
    }
    return jsonify(analysis)


@app.route("/api/cannibalization", methods=["POST"])
def api_cannibalization():
    models = get_models()
    if "file" in request.files and request.files["file"].filename:
        csv_text = request.files["file"].read().decode("utf-8", errors="replace")
        try:
            rows = parse_gsc_csv_rows(csv_text)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        min_impr = int(request.form.get("min_impressions", 0) or 0)
        source_label = request.files["file"].filename
    else:
        payload = request.get_json(silent=True) or {}
        if payload.get("csv_text"):
            try:
                rows = parse_gsc_csv_rows(str(payload["csv_text"]))
            except ValueError as exc:
                return jsonify({"error": str(exc)}), 400
            source_label = "Uploaded CSV"
        else:
            site_id = str(payload.get("site_id", "ALL"))
            rows = get_builtin_gsc_rows()
            if site_id and site_id != "ALL":
                rows = [r for r in rows if str(r["site_id"]) == site_id]
            source_label = f"Fintech GSC Benchmark ({site_id})"
        min_impr = int(payload.get("min_impressions", 100) or 0)

    results = audit_gsc_rows(rows, models=models, min_impressions=min_impr)
    flagged = sum(1 for r in results if float(r["cannibalization_risk"]) >= 0.5)
    mismatches = sum(1 for r in results if int(r["top_url_intent_mismatch"]) == 1)

    return jsonify(
        {
            "source": source_label,
            "clusters": len(results),
            "flagged_cannibalized": flagged,
            "intent_mismatches": mismatches,
            "results": results,
        }
    )


@app.route("/api/metrics", methods=["GET"])
def api_metrics():
    return jsonify(get_summary())


if __name__ == "__main__":
    app.run(debug=False, host="0.0.0.0", port=5000)
