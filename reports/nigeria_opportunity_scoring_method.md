# Fryia NG — Opportunity scoring method

This is a prioritisation heuristic, not a trained predictive model and not an estimate of user demand or adoption.

## Unit of analysis

A search-intent cluster (for example, USDT-to-NGN off-ramp, merchant acceptance, trust and reserves) built from the supplied audit observations.

## Inputs

- Search gap: share of audited queries in the cluster where cNGN is absent from the Google top 10.
- AI gap: share of assistant responses in the cluster that do not mention cNGN.
- Business relevance: manually assigned priority weight, with rationale.
- Evidence quality: source completeness and freshness; low-quality evidence reduces confidence, not the observed gap.

## Score

opportunity_score = 100 × business_weight × (0.6 × search_gap + 0.4 × ai_gap)

Clamp the final score to 0–100. The 60/40 split and business weights are analyst assumptions and must be configurable. If a channel has no observations for a cluster, exclude that channel and renormalise the remaining channel weights; do not treat missing as zero.

## Interpretation

- High score: investigate the opportunity first.
- Score does not mean search volume, revenue, conversion probability, or expected adoption.
- No supervised model is trained because there are no historical labels connecting query features to cNGN acquisition, transactions or retention.

## ML roadmap

1. Build query intent and topic features using the existing Fryia intent classifier, preserving existing evaluation and leakage controls.
2. Collect repeated time-stamped query/rank observations and comparable route quotes.
3. Obtain outcome labels (qualified leads, wallet activations, successful transactions, retained users) with privacy-safe aggregation and a documented consent/legal basis.
4. Only then train and evaluate an outcome model with time-based and entity/group-based holdouts. Report calibration, precision/recall and segment performance. Do not claim adoption prediction from SERP rankings alone.
