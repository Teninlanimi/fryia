# Nigeria Market Intelligence Data

This directory contains Nigeria-specific research inputs for Fryia. It is additive: existing fintech datasets and model artifacts remain unchanged.

## Data layers

- `raw/`: immutable source exports and downloaded documents.
- `processed/`: normalized records ready for analysis.
- `benchmarks/`: manually reviewed evaluation sets and dated audit snapshots.

## Evidence rules

1. Preserve the original source URL and the date/time observed for every externally collected fact.
2. Record publication date separately from observation date.
3. Never treat a search result, model answer, social post, or market estimate as an official fact without checking its origin.
4. Use `verification_status` values: `unreviewed`, `verified`, `disputed`, `stale`, `rejected`.
5. Leave unknown values empty; do not infer missing prices, adoption, holder counts, or transaction volumes.
6. Keep each audit run as a dated snapshot. Do not overwrite older observations.
7. Search interest is not absolute search volume; rankings are not adoption; wallet addresses are not necessarily unique people or Nigerian residents.
8. Do not label cNGN as cheaper, safer, more liquid, or more widely adopted without comparable evidence.

## CSV templates

- `search_queries_template.csv`: query-level search observations and labels.
- `stablecoin_market_template.csv`: comparable asset/provider/route observations.
- `cngn_metrics_template.csv`: dated cNGN ecosystem measurements.
- `evidence_corpus_template.jsonl`: one JSON evidence record per line.

Templates contain headers only. Add sourced observations after verification.

## Baseline audit

Import the December 2026 cNGN discovery audit as a dated benchmark, preserving its original workbook/PDF and recording which file and sheet each observation came from. If two source files disagree, retain both observations and mark the discrepancy for reconciliation.