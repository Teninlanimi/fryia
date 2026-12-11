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
- **Interactive Web App (`app.py` for Vercel / Flask) & Streamlit App (`streamlit_app.py`):**
  - `app.py` exports a lightweight pure-Python Flask app (`requirements.txt` contains only `Flask`) backed by `artifacts/lightweight_models.json` with verified `1e-6` numerical parity to the `scikit-learn` pipelines.
  - `streamlit_app.py` provides the full local Streamlit workspace for bulk intent classification, semantic clustering, real GSC CSV auditing, and evaluation tables.

## Honest Evaluation & Leakage Audits
Full benchmark results are generated into [`reports/evaluation_report.md`](reports/evaluation_report.md):
- **Entity-Grouped vs Random CV (Fintech Intent):** Evaluated via **5-fold `GroupKFold(entity_group)`** strictly on non-paraphrased queries so the model never memorizes coin/brand names across folds.
- **External Real-Query Benchmark (`ORCAS-I-gold.tsv`):** Evaluated on 636 human-annotated Bing queries from TU Wien Research Data (`GroupKFold(domain)`), plus a zero-shot out-of-domain stress test showing the honest limits of domain-specific training.
- **Site-Grouped GSC Validation:** Cannibalization models are evaluated via **4-fold `GroupKFold(site_id)`** on unseen fintech domains using *predicted* query intents (zero label leakage).

## Quickstart
```bash
# 1. Install full dev/training dependencies
pip install -r requirements.txt -r requirements-dev.txt

# 2. Download real human-annotated ORCAS-I gold benchmark (0.1 MB)
python scripts/download_orcas_gold.py

# 3. Build Stablecoin & Fintech Intent + GSC Cannibalization datasets
python scripts/build_fintech_datasets.py

# 4. Train, run leakage audits, export lightweight weights & enforce CI gates
python scripts/run_pipeline.py

# 5. Run tests (including sklearn <-> pure-Python parity & Flask/Streamlit app checks)
pytest -q

# 6. Launch Flask web app locally (same entrypoint deployed on Vercel)
python app.py

# Or launch the Streamlit app locally
streamlit run streamlit_app.py
```
