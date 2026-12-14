# Fryia — Synthetic Retention Demonstration Method

## Purpose

This module demonstrates how cNGN could analyse customer engagement and retention after authorised product-event data becomes available. No actual cNGN customer or transaction records were supplied for this prototype.

## Synthetic data

The generator creates 600 reproducible fictional records using a fixed random seed. It includes:
- Signup cohort month and cohort maturity.
- Acquisition channel.
- Days since signup and last activity.
- Active days and transaction counts.
- Successful and failed transaction counts.
- A synthetic first-30-day retention outcome.
- A separate probabilistic next-30-day churn outcome.

All generated IDs use the DEMO prefix. The data is illustrative and must not be interpreted as a sample of cNGN's real user base.

## Cohort definition

The first-30-day retention outcome is evaluated only for mature cohorts with at least 30 days since signup. The dashboard reports eligible users and retained users by signup month and acquisition channel. This allows a demonstration of how organic-search cohorts could be compared with other acquisition sources. Recent cohorts that have not completed the 30-day observation window are excluded from the cohort retention denominator.

This is a synthetic demonstration of the metric definition. A production implementation should use event timestamps and a clearly agreed definition of a qualifying return event.

## Churn model demonstration

The offline training script fits a StandardScaler + Logistic Regression pipeline to predict the synthetic next-30-day churn label from:
- Days since last activity.
- Active days in the previous 90 days.
- Transaction count in the previous 90 days.
- Failed transactions in the previous 90 days.

A stratified train/test split is used for a basic reproducible demonstration. The generated evaluation report is explicitly labelled synthetic-only.

Because both features and labels are generated from a designed simulation process, reported metrics do not establish real-world predictive performance. They must not be used to claim production readiness or expected cNGN churn-prediction accuracy.

## Deployed dashboard risk bands

The deployed Flask dashboard uses a transparent heuristic score for illustrative risk segmentation so that the serverless runtime does not need the full scikit-learn stack. It is not the Logistic Regression model and is not a production churn prediction.

## Requirements before production use

1. Obtain approved, privacy-safe, purpose-limited product event data.
2. Define activation, repeat use, inactivity and churn with the cNGN product team.
3. Build event-time features that only use information available at prediction time.
4. Use time-based train/validation/test splits to avoid future leakage.
5. Evaluate calibration, precision/recall, PR-AUC and segment stability.
6. Assess class imbalance and model drift.
7. Validate whether retention interventions improve outcomes through controlled experiments.
8. Apply access controls, retention limits, aggregation and privacy safeguards.

## Run

```bash
python scripts/train_retention_demo.py
```

This writes `reports/synthetic_retention_model_evaluation.json`. The output is for engineering demonstration only.
