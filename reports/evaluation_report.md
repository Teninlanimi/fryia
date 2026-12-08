# Stablecoin & Fintech SEO Model — Honest Evaluation Report

## 1. Dataset Provenance & Split Design
- **Fintech & Stablecoin Intent Corpus:** 442 queries (260 original + controlled variants) across 24 entity groups. Evaluated with **5-fold GroupKFold(entity_group)** strictly on non-paraphrased original queries.
- **ORCAS-I Gold Benchmark (External Real Bing Queries):** 636 human-annotated queries across 411 domains (Abstain excluded). Evaluated with **5-fold GroupKFold(domain)**.
- **Fintech GSC Cannibalization Benchmark:** 507 query-page rows aggregated into 240 clusters across 12 fintech sites (cannibalization base rate: 52.5%). Evaluated with **4-fold GroupKFold(site_id)**.

## 2. Stablecoin & Fintech Search Intent (Entity-Grouped 5-Fold CV)
| model | accuracy | macro_f1 | weighted_f1 | ece |
| --- | --- | --- | --- | --- |
| MajorityBaseline | 0.3385 | 0.1264 | 0.1712 | 0.0013 |
| LexiconRuleBaseline | 0.7885 | 0.7888 | 0.7887 | 0.2770 |
| TFIDF+LogReg | 0.8000 | 0.8045 | 0.7997 | 0.0430 |
| TFIDF+CalibratedSVC | 0.7962 | 0.7990 | 0.7963 | 0.0460 |
| CatBoostHybrid | 0.7923 | 0.7957 | 0.7915 | 0.0558 |

### Leakage Comparison: Random Stratified CV (Inflated) vs Entity-Grouped CV
| model | accuracy | macro_f1 | weighted_f1 | ece |
| --- | --- | --- | --- | --- |
| MajorityBaseline | 0.3394 | 0.1267 | 0.1720 | 0.0000 |
| LexiconRuleBaseline | 0.8167 | 0.8114 | 0.8149 | 0.2855 |
| TFIDF+LogReg | 0.9253 | 0.9255 | 0.9252 | 0.0880 |
| TFIDF+CalibratedSVC | 0.9344 | 0.9354 | 0.9343 | 0.0816 |
| CatBoostHybrid | 0.8756 | 0.8756 | 0.8751 | 0.0494 |

**Selected Intent Model:** `TFIDF+LogReg`

## 3. ORCAS-I Gold External IR Benchmark (Domain-Grouped 5-Fold CV)
| model | accuracy | macro_f1 | weighted_f1 | ece |
| --- | --- | --- | --- | --- |
| MajorityBaseline | 0.6635 | 0.2659 | 0.5293 | 0.1537 |
| LexiconRuleBaseline | 0.7484 | 0.5478 | 0.7054 | 0.2647 |
| TFIDF+LogReg | 0.7107 | 0.6546 | 0.7071 | 0.0616 |
| TFIDF+CalibratedSVC | 0.7123 | 0.6168 | 0.6981 | 0.0734 |
| CatBoostHybrid | 0.7233 | 0.6433 | 0.7199 | 0.0347 |

### Out-of-Domain Stress Test (Fintech-Trained -> ORCAS-I Gold Zero-Shot)
- Accuracy: `0.5566` | Macro-F1: `0.4431`
- *Honest takeaway:* Domain-specialized fintech intent models do not transfer zero-shot to general consumer web queries (e.g., medical/entertainment queries in ORCAS-I) without domain-broad training data.

## 4. Keyword Cannibalization & Query-Page Audit (Site-Grouped 4-Fold CV)
| model | pr_auc | precision_at_20 | f1 | precision | recall |
| --- | --- | --- | --- | --- | --- |
| NaiveRule(n_urls>=2) | 0.5502 | 0.6000 | 0.7099 | 0.5502 | 1.0000 |
| HeuristicSeverity | 0.8737 | 1.0000 | 0.7789 | 0.6667 | 0.9365 |
| LogisticRegression | 0.9995 | 1.0000 | 0.9880 | 0.9920 | 0.9841 |
| CatBoost | 0.9995 | 1.0000 | 0.9880 | 1.0000 | 0.9762 |

**Selected Cannibalization Model:** `LogisticRegression`