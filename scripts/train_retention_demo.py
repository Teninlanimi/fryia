"""Train and evaluate the illustrative retention classifier on synthetic data."""
from __future__ import annotations
import json
from pathlib import Path
from src.retention.churn_model import train_synthetic_churn_model
from src.retention.synthetic_data import generate_synthetic_users

ROOT = Path(__file__).resolve().parents[1]
def main() -> None:
    _, metrics = train_synthetic_churn_model(generate_synthetic_users())
    output = ROOT / "reports" / "synthetic_retention_model_evaluation.json"
    output.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2))
if __name__ == "__main__":
    main()
