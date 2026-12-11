# cNGN discovery audit benchmarks

These files represent dated observations from the user's supplied research. They
are not live SERP results, search-volume estimates, transaction data, or proof of
adoption.

## Source inventory

- cNGN Adoption Funnel – Weekend Audit (Completed).xlsx: audit dated 7 Dec
  2026; 25 Google search phrases and 10 assistant prompt/response observations.
- cNGN Adoption Funnel.pdf: separate 7 Dec 2026 PDF snapshot.
- cNGN Discovery Audit: separate 6 Dec 2026 PDF snapshot.
- cngn_search_audit_index_2026-12-07.csv: normalized source-row index (25 rows).
- cngn_ai_visibility_index_2026-12-07.csv: normalized source-row index (10 rows).
- cngn_official_snapshot_2026-12-10.csv: later issuer-published snapshot.
- nigeria_provider_fee_observations.csv: Quidax published fee observations.
- cngn_networks_2026-12-11.csv: network codes listed in cNGN documentation.

## Known discrepancies

The workbook executive summary reports 14/25 Google top-10 observations (56%).
The PDF snapshots report 13/25 (52%). Keep the values source-specific until the
underlying SERP capture records are checked. Do not silently select one figure.

The workbook reports AI mentions in 6/10 prompts. Use its prompt-level records
for this snapshot and preserve PDF summaries independently.

The workbook's 5 Dec 2026 subtitle reports ~₦4.5B supply, 16,697 holders and
~₦841.9B total volume. The issuer page snapshot on 10 Dec reports ~₦4B
circulation, 16,507 holders and ~₦815.9B total traded volume. Keep both dated
snapshots; metric definitions and the apparent total-volume decrease need
clarification from the issuer.

## Reproducible import

Run:

    python scripts/import_cngn_audit_workbook.py "path/to/workbook.xlsx"

The importer writes the exact Search audit and AI assistant check rows,
preserving source columns and appending provenance. It intentionally creates no
weekly funnel rows because the source sheet is empty.

Then run:

    python scripts/score_nigeria_opportunities.py

The scorer produces an interpretable prioritisation heuristic, not a trained
model, demand estimate or adoption prediction. The scoring assumptions are
documented in reports/nigeria_opportunity_scoring_method.md.

## Data discipline

- Keep search visibility distinct from search volume.
- Treat holder counts as addresses, not unique people.
- Keep fees, spreads, network costs and payout costs separate.
- Do not replace missing cost/rate observations with zero.
- Label issuer/provider claims as self-published until independently verified.
- Do not claim cNGN is cheaper than USDT off-ramps without time-matched quotes.
