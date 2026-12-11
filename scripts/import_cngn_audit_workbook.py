"""Import the supplied cNGN audit workbook into provenance-aware CSV datasets.

Usage:
  python scripts/import_cngn_audit_workbook.py path/to/workbook.xlsx

The script preserves source observations verbatim and does not treat them as
verified market facts. It intentionally does not create weekly funnel rows
because the supplied workbook's weekly sheet is empty.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "nigeria" / "benchmarks"
SOURCE_NAME = "cNGN Adoption Funnel – Weekend Audit (Completed).xlsx"
AUDIT_DATE = "2026-12-07"


def export_sheet(workbook, sheet_name: str, output_name: str, source_type: str,
                 record_prefix: str, note: str) -> int:
    sheet = workbook[sheet_name]
    rows = list(sheet.iter_rows(values_only=True))
    headers = [str(value) if value is not None else "" for value in rows[0]]
    provenance = [
        "audit_date", "country", "source_document", "source_type",
        "record_id", "evidence_status", "interpretation_note",
    ]
    count = 0
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / output_name).open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(headers + provenance)
        for row_number, row in enumerate(rows[1:], start=1):
            if not any(value is not None for value in row):
                continue
            writer.writerow(list(row) + [
                AUDIT_DATE, "Nigeria", SOURCE_NAME, source_type,
                f"{record_prefix}-{row_number:02d}", "unverified_observation", note,
            ])
            count += 1
    return count


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("workbook", type=Path)
    args = parser.parse_args()
    workbook = load_workbook(args.workbook, data_only=False)

    search_count = export_sheet(
        workbook, "Search audit", "cngn_search_audit_full_2026-12-07.csv",
        "manual_search_snapshot", "SEARCH",
        "Transcribed from the workbook; rankings and notes are observations from "
        "that audit date, not current live results or search-volume measurements.",
    )
    ai_count = export_sheet(
        workbook, "AI assistant check", "cngn_ai_visibility_audit_full_2026-12-07.csv",
        "manual_ai_assistant_snapshot", "AI",
        "Transcribed from the workbook; assistant outputs depend on prompt, "
        "model version and web access.",
    )
    print(f"Exported {search_count} search observations and {ai_count} AI observations.")
    print("No weekly funnel records were generated; the source sheet is empty.")


if __name__ == "__main__":
    main()
