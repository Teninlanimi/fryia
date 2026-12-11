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

## Nigeria Market Intelligence — Fryia NG

Fryia now includes a Nigeria-first research layer with cNGN as the naira-referenced baseline. It extends the existing SEO/ML system rather than replacing it.

### Research workflow

1. **Evidence ingestion:** import the supplied cNGN discovery workbook into dated, provenance-labelled search and AI observation tables. The import preserves the source sheet columns and does not fabricate weekly funnel records.
2. **Market evidence:** archive issuer-published cNGN snapshots, documented network support, provider-published fee schedules and primary regulatory references. Provider/issuer claims remain labelled as such.
3. **Discovery intelligence:** inspect query-level Google visibility and AI-assistant mentions by user intent. Search visibility is not search volume.
4. **Opportunity prioritisation:** generate a transparent heuristic ranking of discovery gaps. It is not a trained predictive model and does not estimate adoption, revenue or user demand.
5. **Demo interface:** the Streamlit workspace includes a Nigeria Market Intelligence tab for the dated snapshots, fee observations, search/AI audit rows and opportunity scores.

### Nigeria quickstart

The workbook is a research input and is not bundled into the repository. Place the supplied workbook locally, then run:

```bash
python scripts/import_cngn_audit_workbook.py "path/to/cNGN Adoption Funnel – Weekend Audit (Completed).xlsx"
python scripts/score_nigeria_opportunities.py
streamlit run streamlit_app.py
```

The importer requires openpyxl, included in requirements-dev.txt.

### Evidence and modelling guardrails

- The 7 Dec 2026 workbook reports 14/25 Google top-10 results; the 6 and 7 Dec PDF snapshots report 13/25. Both source-specific figures are retained.
- The workbook's 5 Dec cNGN metrics differ from the issuer website snapshot on 10 Dec. These are not averaged or silently reconciled.
- Current provider fee observations are incomplete and not time-matched across routes. Fryia does not claim cNGN is cheaper than direct USDT-to-NGN off-ramps.
- The CBN's non-security virtual asset regulations took effect on 5 Nov 2026. Payment, transfer, settlement, remittance and merchant-acceptance use is subject to activity-specific token approval and licensing/authorisation requirements. Do not infer a provider's current legal status from an older directory or programme reference.
- No weekly funnel, search-volume, unique-user or retention data is available in the supplied evidence. Missing values remain missing.
- Supervised adoption prediction is deferred until reliable outcome labels (such as opt-in wallet activations, successful transactions and retention) exist.

See [the Nigeria market evidence report](reports/nigeria_market_evidence_2026-12-11.md), [opportunity scoring method](reports/nigeria_opportunity_scoring_method.md), and [benchmark provenance notes](data/nigeria/benchmarks/README.md).
