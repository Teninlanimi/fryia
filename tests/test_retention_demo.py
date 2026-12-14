from src.retention.analytics import build_retention_summary, demo_churn_risk_score
from src.retention.churn_model import train_synthetic_churn_model
from src.retention.synthetic_data import generate_synthetic_users

def test_synthetic_data_is_reproducible_and_explicitly_demo():
    first = generate_synthetic_users(80, seed=7)
    assert first == generate_synthetic_users(80, seed=7)
    assert len(first) == 80 and first[0]["user_id"].startswith("DEMO-")
    assert "churned_next_30d" in first[0]

def test_retention_summary_is_bounded_and_has_mature_cohorts():
    rows = generate_synthetic_users(120)
    summary = build_retention_summary(rows)
    assert summary["user_count"] == 120
    assert summary["eligible_users"] > 0
    assert 0 <= summary["retention_rate"] <= 1
    assert summary["cohorts"]
    assert any(row["acquisition_channel"] == "organic_search" for row in summary["channel_retention"])
    assert sum(x["users"] for x in summary["risk_segments"]) == 120
    assert 0 <= demo_churn_risk_score(rows[0]) <= 1

def test_synthetic_churn_model_reports_synthetic_scope():
    _, metrics = train_synthetic_churn_model(generate_synthetic_users(160))
    assert metrics["evaluation_data"] == "synthetic_only"
    assert metrics["target"] == "churned_next_30d"
    assert metrics["test_rows"] > 0
    assert "not validated" in metrics["warning"]
