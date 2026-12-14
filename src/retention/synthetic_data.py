"""Deterministic synthetic cNGN-style user activity for a clearly labelled demo."""
from __future__ import annotations
import random

def generate_synthetic_users(n_users: int = 600, seed: int = 42) -> list[dict[str, object]]:
    """Generate reproducible fictional activity and future-outcome labels."""
    if n_users < 1:
        raise ValueError("n_users must be positive")
    rng = random.Random(seed)
    today_year, today_month = 2026, 12
    rows = []
    channels = ("organic_search", "direct", "referral", "partner")
    for index in range(n_users):
        cohort_offset = rng.randrange(6)
        month_index = today_year * 12 + today_month - 1 - cohort_offset
        cohort_year, cohort_month_num = divmod(month_index, 12)
        cohort_month = f"{cohort_year:04d}-{cohort_month_num + 1:02d}"
        days_since_signup = max(1, cohort_offset * 30 + rng.randint(1, 29))
        cohort_mature = days_since_signup >= 30
        acquisition = rng.choices(channels, weights=(0.48, 0.22, 0.18, 0.12), k=1)[0]
        engagement = rng.random()
        activity_days = max(0, min(90, int(engagement * 42 + rng.gauss(8, 9))))
        transaction_count = max(0, int(activity_days * (0.18 + engagement * 0.25) + rng.gauss(1, 2)))
        failed = max(0, int(transaction_count * rng.uniform(0.0, 0.18)))
        days_since_last = max(0, min(90, int((1 - engagement) * 62 + rng.gauss(0, 10))))
        if transaction_count == 0:
            days_since_last = min(90, max(days_since_last, rng.randint(31, 90)))
        retained_30d = int(transaction_count > 0 and rng.random() < (0.15 + 0.75 * engagement))
        failure_rate = failed / max(1, transaction_count)
        future_churn_probability = min(0.92, 0.08 + 0.65 * (1 - engagement) + 0.15 * failure_rate)
        churned_next_30d = int(rng.random() < future_churn_probability)
        rows.append({
            "user_id": f"DEMO-{index + 1:04d}",
            "cohort_month": cohort_month,
            "cohort_mature": int(cohort_mature),
            "acquisition_channel": acquisition,
            "days_since_signup": days_since_signup,
            "active_days_90d": activity_days,
            "transaction_count_90d": transaction_count,
            "successful_transactions_90d": max(0, transaction_count - failed),
            "failed_transactions_90d": failed,
            "days_since_last_activity": days_since_last,
            "retained_30d": retained_30d,
            "churned_next_30d": churned_next_30d,
        })
    return rows
