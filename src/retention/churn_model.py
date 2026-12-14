"""Offline ML demonstration for synthetic retention data.

Metrics from this module describe synthetic data only, not actual cNGN customers.
"""
from __future__ import annotations
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["days_since_last_activity", "active_days_90d",
            "transaction_count_90d", "failed_transactions_90d"]

def train_synthetic_churn_model(rows: list[dict[str, object]], random_state: int = 42):
    if len(rows) < 30:
        raise ValueError("At least 30 synthetic records are required for the demo split.")
    x = [[float(row[key]) for key in FEATURES] for row in rows]
    y = [int(not int(row["retained_30d"])) for row in rows]
    if len(set(y)) < 2:
        raise ValueError("Synthetic data must contain both retained and inactive examples.")
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.25, random_state=random_state, stratify=y)
    model = make_pipeline(StandardScaler(), LogisticRegression(
        max_iter=1000, class_weight="balanced", random_state=random_state))
    model.fit(x_train, y_train)
    predicted = model.predict(x_test)
    metrics = {"evaluation_data": "synthetic_only", "train_rows": len(x_train),
        "test_rows": len(x_test), "accuracy": round(float(accuracy_score(y_test, predicted)), 4),
        "precision": round(float(precision_score(y_test, predicted, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, predicted, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, predicted, zero_division=0)), 4),
        "warning": "Synthetic-data demonstration; not validated on actual cNGN customers."}
    return model, metrics
