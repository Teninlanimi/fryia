# Fryia — Stablecoin & Fintech SEO Intelligence

An end-to-end, leakage-audited ML system and Streamlit tool for SEO teams working in **stablecoins, cross-border payments, and fintech infrastructure**.

## Why This Project Exists
Standard SEO scripts fail in two predictable ways:
1. **Naive keyword intent rules** break on implicit fintech queries (e.g., `"usdc reserve fund blackrock"`, `"mica non euro cap"`, `"circle mint business application"`) and produce uncalibrated scores.
2. **Naive cannibalization detectors (`n_urls >= 2`)** flood SEOs with false positives (45% false-positive rate in our multi-site benchmark) by flagging healthy brand sitelinks and distinct-intent doc/pricing pairs while failing to prioritize **intent-mismatch collisions** (e.g., a glossary or blog post outranking a transactional API/product page).

## Architecture
- **Module 1 — Query-Only Search Intent Classifier (`src/models/intent_classifier.py`):**
  Classifies queries into `informational`, `commercial`, `transactional`, and `navigational` using word + character n-grams (`char_wb`) and bounded structural features. Strictly avoids clicked-URL features so pre-publish keyword research stays leakage-free.
- **Module 2 — GSC Keyword Cannibalization & Query-Page Matcher (`src/features/cannibalization_features.py`, `src/models/cannibalization_model.py`):**
  Aggregates Google Search Console `(query, page, clicks, impressions, ctr, position)` exports into query clusters with HHI, normalized entropy, rank spread, CTR-vs-expected ratio, query-slug similarity, regional path detection, and **predicted intent-vs-page-type mismatch**, ranking clusters by business impact (`risk * log1p(impressions)`).
- **Interactive SEO App (`app.py`):**
  Streamlit interface for bulk intent classification + semantic clustering, real GSC CSV cannibalization auditing, and live inspection of the honest evaluation benchmarks.

## Honest Evaluation & Leakage Audits
Full benchmark results are generated into [`reports/evaluation_report.md`](reports/evaluation_report.md):
- **Entity-Grouped vs Random CV (Fintech Intent):** Evaluated via **5-fold `GroupKFold(entity_group)`** strictly on non-paraphrased queries so the model never memorizes coin/brand names across folds.
- **External Real-Query Benchmark (`ORCAS-I-gold.tsv`):** Evaluated on 636 human-annotated Bing queries from TU Wien Research Data (`GroupKFold(domain)`), plus a zero-shot out-of-domain stress test showing the honest limits of domain-specific training.
- **Site-Grouped GSC Validation:** Cannibalization models are evaluated via **4-fold `GroupKFold(site_id)`** on unseen fintech domains using *predicted* query intents (zero label leakage).

## Quickstart
```bash
# 1. Download real human-annotated ORCAS-I gold benchmark (0.1 MB)
python scripts/download_orcas_gold.py

# 2. Build Stablecoin & Fintech Intent + GSC Cannibalization datasets
python scripts/build_fintech_datasets.py

# 3. Train, run leakage audits, enforce CI evaluation gates & generate report
python scripts/run_pipeline.py

# 4. Run tests
pytest -q

# 5. Launch the Streamlit app
streamlit run app.py
```
