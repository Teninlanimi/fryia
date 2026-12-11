"""Lightweight validation for Nigeria market-intelligence records.

The validators intentionally check structure, not truth. Evidence must still be
reviewed against its source before a record is marked verified.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any

SEARCH_REQUIRED = {
    "query_id", "query", "country", "intent", "topic",
    "source_url", "observed_at", "verification_status",
}
MARKET_REQUIRED = {
    "observation_id", "country", "asset_symbol", "provider",
    "use_case", "source_url", "observed_at", "verification_status",
}
METRIC_REQUIRED = {
    "metric_id", "asset_symbol", "metric_name", "metric_value",
    "unit", "observed_at", "source_url", "verification_status",
}
VALID_VERIFICATION = {"unreviewed", "verified", "disputed", "stale", "rejected"}
VALID_INTENTS = {"informational", "commercial", "transactional", "navigational", "unknown"}


def _missing(record: dict[str, Any], required: set[str]) -> list[str]:
    return sorted(key for key in required if key not in record or record[key] in (None, ""))


def _valid_timestamp(value: Any) -> bool:
    if not isinstance(value, str) or not value.strip():
        return False
    try:
        datetime.fromisoformat(value.replace("Z", "+00:00"))
        return True
    except ValueError:
        return False


def validate_search_record(record: dict[str, Any]) -> list[str]:
    errors = [f"Missing required field: {key}" for key in _missing(record, SEARCH_REQUIRED)]
    if record.get("country") and record["country"].strip().lower() not in {"nigeria", "ng"}:
        errors.append("country must identify Nigeria for this dataset")
    if record.get("intent") and record["intent"] not in VALID_INTENTS:
        errors.append(f"intent must be one of {sorted(VALID_INTENTS)}")
    errors.extend(_common_checks(record))
    return errors


def validate_market_record(record: dict[str, Any]) -> list[str]:
    errors = [f"Missing required field: {key}" for key in _missing(record, MARKET_REQUIRED)]
    if record.get("country") and record["country"].strip().lower() not in {"nigeria", "ng"}:
        errors.append("country must identify Nigeria for this dataset")
    errors.extend(_common_checks(record))
    return errors


def validate_metric_record(record: dict[str, Any]) -> list[str]:
    errors = [f"Missing required field: {key}" for key in _missing(record, METRIC_REQUIRED)]
    if record.get("asset_symbol") and record["asset_symbol"].casefold() != "cngn":
        errors.append("The initial baseline metrics file is reserved for cNGN; use the market dataset for other assets")
    errors.extend(_common_checks(record))
    return errors


def _common_checks(record: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    status = record.get("verification_status")
    if status and status not in VALID_VERIFICATION:
        errors.append(f"verification_status must be one of {sorted(VALID_VERIFICATION)}")
    observed_at = record.get("observed_at")
    if observed_at and not _valid_timestamp(observed_at):
        errors.append("observed_at must be an ISO-8601 timestamp")
    source_url = record.get("source_url")
    if source_url and not str(source_url).startswith(("https://", "http://")):
        errors.append("source_url must be an HTTP(S) URL")
    return errors
