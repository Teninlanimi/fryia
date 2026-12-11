# cNGN discovery audit benchmarks

These files represent dated observations from the user's supplied research. They
are not live SERP results, search-volume estimates, transaction data, or proof of
adoption.

## Source inventory

- `cNGN Adoption Funnel – Weekend Audit (Completed).xlsx`: audit dated 7 Dec
  2026; 25 Google search phrases and 10 assistant prompt/response observations.
- `cNGN Adoption Funnel.pdf`: separate 7 Dec 2026 PDF snapshot.
- `cNGN Discovery Audit`: separate 6 Dec 2026 PDF snapshot.

## Known discrepancy

The workbook executive summary reports 14/25 Google top-10 observations (56%).
The PDF snapshots report 13/25 (52%). Keep the values source-specific until the
underlying SERP capture records are checked. Do not silently select one figure.

The workbook's AI summary reports 6/10 mentions. Preserve its prompt-level
records independently from PDF summaries; the PDF variants do not describe
the same AI result detail consistently.

## Market metrics in workbook

The workbook subtitle reports approximately ₦4.5B supply, 16,697 holders and
approximately ₦841.9B total volume as of 5 Dec 2026. These are workbook-reported
figures and have not been independently verified here. The volume window and
definition are not stated in the subtitle. Holder counts must not be interpreted
as unique people.

## Missing data

The workbook's `Funnel by week` sheet has no weekly observations. No weekly
wallet, return-rate, or Google Trends series is inferred or generated.

## Reproducible import

Run:

```bash
python scripts/import_cngn_audit_workbook.py "path/to/cNGN Adoption Funnel – Weekend Audit (Completed).xlsx"
```

The importer writes the 25 search and 10 AI observation rows with source,
date, country, record ID and evidence-status columns. Source notes remain
verbatim. Claims inside those notes require independent verification before
being used as factual market or regulatory statements.
