# Fryia — cNGN SEO & Customer Intelligence

Fryia is an ML-powered SEO and customer-intelligence prototype designed around cNGN. Its primary objective is to help cNGN improve organic discovery, understand search intent, prioritise content improvements, analyse conversion journeys, and demonstrate how customer-retention analytics could work once authorised product data is available.

## Product focus

### 1. SEO intelligence — primary capability
- cNGN search-intent classification using the existing query-only ML pipeline.
- Keyword and topic clustering for cNGN use cases.
- Search visibility and AI-answer discovery audits using dated, source-labelled observations.
- Content opportunity prioritisation and query-to-page cannibalisation analysis.
- Future integration point for Google Search Console data to measure impressions, clicks, CTR and position over time.

### 1A. Explainable semantic clustering and opportunity scoring
- Query clustering combines corpus TF-IDF word/character features with explicit, inspectable topic anchors (reserves/regulation, enterprise settlement, developer integration, KYB, treasury/FX, on-ramp and branded navigation).
- Average-link assignment avoids single-link chaining; unrelated queries can remain singleton clusters rather than being forced together.
- Each query receives a cNGN relevance label (Direct, Transferable, Adjacent, Indirect or Low), market/entity context, a funnel stage, a content angle and a recommended action.
- Opportunity scoring uses the documented weights: intent value 30%, cNGN relevance 25%, visibility gap 20%, commercial relevance 15% and evidence quality 10%.
- When no GSC visibility-gap evidence is supplied, that component remains null and the score is normalised over available components. The UI labels the result provisional and query-only; it does not infer search volume, rankings, conversion or revenue.
- The Flask endpoint accepts optional `visibility_gap_by_query` values (0–100) keyed by exact query when the user has evidence to supply: 0 means no observed cNGN visibility gap; 100 means a severe observed gap. Include a dated, source-backed estimate. Scores are not silently populated from a keyword-only sample.

### Confidence is not accuracy
- Per-query confidence is the maximum predicted class probability; the batch average is descriptive model confidence only.
- Classification accuracy requires ground-truth human labels. Held-out GroupKFold and out-of-domain benchmark metrics remain in the Model Validation view and are explicitly not presented as the accuracy of a newly uploaded query batch.

### 2. Conversion intelligence — measurement framework
- Connect organic landing-page discovery to meaningful product actions.
- Track eligible events such as documentation visits, wallet/onboarding starts and completed activation steps where instrumentation and permissions allow.
- Distinguish search visibility, website conversion and actual product adoption; they are not interchangeable.

### 3. Retention intelligence — synthetic demonstration
- Cohort retention, repeat activity and engagement segmentation.
- A reproducible synthetic dataset and Logistic Regression training workflow demonstrate a possible churn-risk pipeline.
- The deployed dashboard uses clearly labelled synthetic demonstration data. It does not contain real cNGN customer records.
- Synthetic model metrics must never be represented as performance on real cNGN customers. Retraining and temporal validation on authorised, anonymised product events would be required before operational use.

## Architecture

- Flask app in `app.py` is the Vercel deployment entrypoint.
- Streamlit app in `streamlit_app.py` is the local research/training workspace.
- Existing SEO intent, clustering, GSC cannibalisation and leakage-audited evaluation components are preserved. The generic fintech-trained intent model is a reusable baseline applied to cNGN queries; the small cNGN audit is not enough to claim a cNGN-fine-tuned model.
- `src/retention/` contains synthetic-data generation, cohort analytics and an offline churn-classification demonstration.
- `data/nigeria/benchmarks/` contains the real, dated cNGN search/AI audit and issuer/provider evidence used in the prototype.

Generic fintech and ORCAS datasets are retained only as external model-development/evaluation benchmarks. They are not presented as cNGN search data or customer data.

## Evidence and modelling guardrails

- The cNGN search audit is a manually recorded historical snapshot, not live ranking data or search volume.
- The supplied workbook and PDF snapshots contain a 13/25 versus 14/25 discrepancy; source-specific observations remain separate.
- Issuer metrics are issuer-published and not independently re-performed.
- Search visibility does not prove conversion, adoption or retention.
- No real cNGN customer-level activity or retention dataset was supplied.
- Retention dashboard data is synthetic and labelled as such.
- The retention risk bands shown in the deployed prototype are transparent heuristic demonstrations. The Logistic Regression training script is an offline synthetic-data experiment, not a production churn model.
- Real churn modelling requires an agreed inactivity definition, consented/authorised data, privacy controls, representative labels, class-imbalance handling and time-based validation.
- No claim is made that cNGN is cheaper, safer, faster or more liquid than alternatives without comparable evidence.

## Quickstart

```bash
pip install -r requirements.txt -r requirements-dev.txt
pytest -q
python app.py
```

See [the synthetic retention method and limitations](reports/retention_demo_method.md).\n\nRun the offline synthetic retention model demonstration:

```bash
python scripts/train_retention_demo.py
```

Launch the local Streamlit workspace:

```bash
streamlit run streamlit_app.py
```

Import the supplied cNGN discovery workbook when available locally:

```bash
python scripts/import_cngn_audit_workbook.py "path/to/cNGN Adoption Funnel – Weekend Audit (Completed).xlsx"
python scripts/score_nigeria_opportunities.py
```

## Key endpoints

- `GET /health` — service health.
- `POST /api/intent` — cNGN search-intent classification, semantic topic groups, confidence explanation and transparent opportunity scoring; accepts optional evidence-backed `visibility_gap_by_query` scores.
- `POST /api/cannibalization` — query/page audit using an uploaded GSC export or external validation benchmark.
- `GET /api/nigeria` — cNGN evidence snapshot and discovery audit.
- `GET /api/retention-demo` — synthetic retention and cohort analytics, explicitly marked as demo data.

## Research objective

Fryia demonstrates how machine learning and SEO can support a customer lifecycle:

**Discover cNGN → understand the product → take a meaningful action → continue using it.**

The next production step would be access to approved cNGN Search Console, website analytics and privacy-safe product event data, followed by measurement design and validation with the cNGN team.
