"""Deterministic synthetic cNGN-style user activity for a clearly labelled demo."""
from __future__ import annotations
import random
from datetime import date, timedelta

def generate_synthetic_users(n_users: int = 600, seed: int = 42) -> list[dict[str, object]]:
    """Generate reproducible, fictional user-level activity records."""
    if n_users < 1:
        raise ValueError("n_users must be positive")
    rng = random.Random(seed)
    today = date(2026, 12, 14)
    rows = []
    channels = ("organic_search", "direct", "referral", "partner")
    for index in range(n_users):
        cohort_offset = rng.randrange(6)
        cohort_start = today.replace(day=1) - timedelta(days=30 * cohort_offset)
        cohort_month = cohort_start.strftime("%Y-%m")
        days_since_signup = max(1, cohort_offset * 30 + rng.randint(1, 29))
        acquisition = rng.choices(channels, weights=(0.48, 0.22, 0.18, 0.12), k=1)[0]
        engagement = rng.random()
        activity_days = max(0, min(90, int(engagement * 42 + rng.gauss(8, 9))))
        transaction_count = max(0, int(activity_days * (0.18 + engagement * 0.25) + rng.gauss(1, 2)))
        failed = max(0, int(transaction_count * rng.uniform(0.0, 0.18)))
        days_since_last = max(0, min(90, int((1 - engagement) * 62 + rng.gauss(0, 10))))
        if transaction_count == 0:
            days_since_last = min(90, max(days_since_last, rng.randint(31, 90)))
        retained = days_since_last <= 30 and transaction_count > 0
        rows.append({
            "user_id": f"DEMO-{index + 1:04d}",
            "cohort_month": cohort_month,
            "acquisition_channel": acquisition,
            "days_since_signup": days_since_signup,
            "active_days_90d": activity_days,
            "transaction_count_90d": transaction_count,
            "successful_transactions_90d": max(0, transaction_count - failed),
            "failed_transactions_90d": failed,
            "days_since_last_activity": days_since_last,
            "retained_30d": int(retained),
        })
    return rows
