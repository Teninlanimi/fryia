"""Descriptive retention analytics and transparent demo risk bands."""
from __future__ import annotations
from collections import defaultdict

def build_retention_summary(rows: list[dict[str, object]]) -> dict[str, object]:
    if not rows:
        return {"user_count": 0, "eligible_users": 0, "returning_users": 0,
                "retention_rate": 0.0, "at_risk_users": 0, "cohorts": [], "channel_retention": [], "risk_segments": []}
    eligible = [r for r in rows if int(r["cohort_mature"]) == 1]
    returning = sum(int(r["retained_30d"]) for r in eligible)
    cohorts = defaultdict(list)
    channels = defaultdict(list)
    for row in eligible:
        cohorts[str(row["cohort_month"])].append(row)
        channels[str(row["acquisition_channel"])].append(row)
    cohort_rows = []
    for month, members in sorted(cohorts.items()):
        retained = sum(int(r["retained_30d"]) for r in members)
        cohort_rows.append({"cohort_month": month, "eligible_users": len(members),
                            "retained_users": retained,
                            "retention_rate": round(retained / len(members), 4)})
    channel_rows = []
    for channel, members in sorted(channels.items()):
        retained = sum(int(r["retained_30d"]) for r in members)
        channel_rows.append({"acquisition_channel": channel, "eligible_users": len(members),
                             "retained_users": retained,
                             "retention_rate": round(retained / len(members), 4)})
    segments = {"high": 0, "medium": 0, "low": 0}
    for row in rows:
        risk = demo_churn_risk_score(row)
        band = "high" if risk >= 0.7 else "medium" if risk >= 0.4 else "low"
        segments[band] += 1
    return {"user_count": len(rows), "eligible_users": len(eligible),
            "returning_users": returning,
            "retention_rate": round(returning / len(eligible), 4) if eligible else 0.0,
            "at_risk_users": segments["high"] + segments["medium"],
            "cohorts": cohort_rows, "channel_retention": channel_rows,
            "risk_segments": [{"segment": k, "users": v} for k, v in segments.items()]}

def demo_churn_risk_score(row: dict[str, object]) -> float:
    """Transparent heuristic score for UI demonstration; not a trained model."""
    recency = min(1.0, float(row["days_since_last_activity"]) / 60.0)
    low_frequency = 1.0 - min(1.0, float(row["transaction_count_90d"]) / 12.0)
    failures = float(row["failed_transactions_90d"])
    successes = float(row["successful_transactions_90d"])
    failure_rate = failures / max(1.0, failures + successes)
    return round(min(1.0, 0.55 * recency + 0.30 * low_frequency + 0.15 * failure_rate), 4)
