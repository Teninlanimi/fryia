import csv
from pathlib import Path

from openpyxl import Workbook

import scripts.import_cngn_audit_workbook as importer


def test_export_sheet_preserves_original_columns_and_provenance(tmp_path, monkeypatch):
    workbook = Workbook()
    sheet = workbook.active
    sheet.title = "Search audit"
    sheet.append(["Search phrase", "Intent", "cNGN in Google top 10?"])
    sheet.append(["convert USDT to naira", "How to buy/use", "No"])
    monkeypatch.setattr(importer, "OUT", tmp_path)

    count = importer.export_sheet(
        workbook,
        "Search audit",
        "search.csv",
        "manual_search_snapshot",
        "SEARCH",
        "Snapshot only",
    )

    assert count == 1
    with (tmp_path / "search.csv").open(encoding="utf-8-sig", newline="") as handle:
        row = next(csv.DictReader(handle))
    assert row["Search phrase"] == "convert USDT to naira"
    assert row["cNGN in Google top 10?"] == "No"
    assert row["country"] == "Nigeria"
    assert row["evidence_status"] == "unverified_observation"
    assert row["record_id"] == "SEARCH-02"
