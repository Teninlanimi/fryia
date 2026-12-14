# cNGN Evidence and Demo Data

This directory contains cNGN-specific evidence used by Fryia's SEO and customer-intelligence prototype.

## Evidence layers

- benchmarks/: dated cNGN search visibility, AI-answer observations, issuer snapshots and source-labelled fee evidence.
- Templates: schemas for collecting future cNGN search, content and market observations.

## Evidence rules

1. Preserve source URL, observation date and publication date.
2. Keep historical snapshots separate when source documents disagree.
3. Search rankings are not search volume; visibility is not conversion or adoption.
4. Issuer and provider statements must remain labelled as such.
5. Missing values remain missing; do not invent cNGN customer, traffic, conversion or transaction data.
6. Do not claim a fee, ranking, adoption or retention advantage without comparable evidence.

## Scope

Fryia's product interface is cNGN-focused. Generic fintech/ORCAS datasets elsewhere in the repository are retained only as external model-development and evaluation benchmarks; they are not presented as cNGN customer or market data.

## Retention demonstration

No actual cNGN customer-level retention dataset was supplied. The retention module therefore generates reproducible fictional records in code. Every dashboard label and evaluation report must identify these records and metrics as synthetic. Do not mix them with the real cNGN search audit or issuer snapshots.
