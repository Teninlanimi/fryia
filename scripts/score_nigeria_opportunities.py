"""Rank Nigerian cNGN discovery gaps from the user's audit exports.

This is a transparent prioritisation heuristic, not a predictive ML model.
Run the workbook importer first, then:
  python scripts/score_nigeria_opportunities.py
"""
from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "data" / "nigeria" / "benchmarks"
SEARCH_FILE = BENCH / "cngn_search_audit_index_2026-12-07.csv"
AI_FILE = BENCH / "cngn_ai_visibility_index_2026-12-07.csv"
OUTPUT = BENCH / "nigeria_opportunity_scores_2026-12-07.csv"

WEIGHTS = {"off_ramp": 1.0, "merchant_acceptance": 1.0, "trust": 0.9,
           "learning": 0.7, "savings": 0.5, "remittance": 0.8}


def cluster(text: str) -> str:
    q = text.casefold()
    if any(k in q for k in ("convert usdt", "usdt to naira", "p2p usdt")):
        return "off_ramp"
    if any(k in q for k in ("accept stablecoin payments", "merchant payment")):
        return "merchant_acceptance"
    if any(k in q for k in ("send money to nigeria", "receive naira from abroad")):
        return "remittance"
    if any(k in q for k in ("safe", "backed", "reserve", "attestation", "scam")):
        return "trust"
    if any(k in q for k in ("yield", "earn interest", "savings")):
        return "savings"
    return "learning"


def read_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(
            f"{path.name} not found. Run scripts/import_cngn_audit_workbook.py first."
        )
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def score(search_rows: list[dict[str, str]], ai_rows: list[dict[str, str]]) -> list[dict]:
    grouped = defaultdict(lambda: {"search_total": 0, "search_gaps": 0,
                                   "ai_total": 0, "ai_gaps": 0})
    for row in search_rows:
        key = cluster(row.get("Search phrase") or row.get("query", ""))
        bucket = grouped[key]
        bucket["search_total"] += 1
        bucket["search_gaps"] += int((row.get("cNGN in Google top 10?") or row.get("cngn_google_top10", "")).strip().casefold() == "no")
    for row in ai_rows:
        key = cluster(row.get("Question asked") or row.get("prompt", ""))
        bucket = grouped[key]
        bucket["ai_total"] += 1
        bucket["ai_gaps"] += int((row.get("Mentions cNGN?") or row.get("mentions_cngn", "")).strip().casefold() == "no")

    results = []
    for key, b in grouped.items():
        components = []
        if b["search_total"]:
            components.append((0.6, b["search_gaps"] / b["search_total"]))
        if b["ai_total"]:
            components.append((0.4, b["ai_gaps"] / b["ai_total"]))
        weight_sum = sum(w for w, _ in components)
        raw = 100 * sum(w * gap for w, gap in components) / weight_sum
        weight = WEIGHTS.get(key, 1.0)
        results.append({
            "cluster": key,
            "search_queries": b["search_total"],
            "search_gap_rate": round(b["search_gaps"] / b["search_total"], 4) if b["search_total"] else "",
            "ai_responses": b["ai_total"],
            "ai_gap_rate": round(b["ai_gaps"] / b["ai_total"], 4) if b["ai_total"] else "",
            "business_weight": weight,
            "opportunity_score": round(min(100, raw * weight), 2),
            "score_type": "heuristic_not_prediction",
        })
    return sorted(results, key=lambda x: x["opportunity_score"], reverse=True)


def main() -> None:
    results = score(read_rows(SEARCH_FILE), read_rows(AI_FILE))
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print(f"Wrote {len(results)} opportunity clusters to {OUTPUT}")


if __name__ == "__main__":
    main()
