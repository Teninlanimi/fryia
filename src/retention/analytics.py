"""Descriptive retention analytics and transparent demo risk bands."""
from __future__ import annotations
from collections import defaultdict

def build_retention_summary(rows: list[dict[str, object]]) -> dict[str, object]:
    if not rows:
        return {"user_count": 0, "returning_users": 0, "retention_rate": 0.0,
                "at_risk_users": 0, "cohorts": [], "risk_segments": []}
    returning = sum(int(r["retained_30d"]) for r in rows)
    cohorts = defaultdict(list)
    for row in rows:
        cohorts[str(row["cohort_month"])].append(row)
    cohort_rows = []
    for month, members in sorted(cohorts.items()):
        retained = sum(int(r["retained_30d"]) for r in members)
        cohort_rows.append({"cohort_month": month, "users": len(members),
                            "retained_users": retained,
                            "retention_rate": round(retained / len(members), 4)})
    segments = {"high": 0, "medium": 0, "low": 0}
    for row in rows:
        risk = demo_churn_risk_score(row)
        band = "high" if risk >= 0.7 else "medium" if risk >= 0.4 else "low"
        segments[band] += 1
    return {"user_count": len(rows), "returning_users": returning,
            "retention_rate": round(returning / len(rows), 4),
            "at_risk_users": segments["high"] + segments["medium"],
            "cohorts": cohort_rows,
            "risk_segments": [{"segment": k, "users": v} for k, v in segments.items()]}

def demo_churn_risk_score(row: dict[str, object]) -> float:
    """Transparent heuristic score for UI demonstration; not a trained model."""
    recency = min(1.0, float(row["days_since_last_activity"]) / 60.0)
    low_frequency = 1.0 - min(1.0, float(row["transaction_count_90d"]) / 12.0)
    failures = float(row["failed_transactions_90d"])
    successes = float(row["successful_transactions_90d"])
    failure_rate = failures / max(1.0, failures + successes)
    return round(min(1.0, 0.55 * recency + 0.30 * low_frequency + 0.15 * failure_rate), 4)
