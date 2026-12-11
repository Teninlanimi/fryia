from src.nigeria.schema import (
    validate_market_record,
    validate_metric_record,
    validate_search_record,
)


def test_valid_nigerian_search_record():
    record = {
        "query_id": "q-001",
        "query": "convert USDT to naira",
        "country": "Nigeria",
        "intent": "transactional",
        "topic": "off-ramp",
        "source_url": "https://example.org/search",
        "observed_at": "2026-12-11T10:00:00Z",
        "verification_status": "unreviewed",
    }
    assert validate_search_record(record) == []


def test_search_record_rejects_non_nigeria_country():
    record = {
        "query_id": "q-001",
        "query": "stablecoin payments",
        "country": "Ghana",
        "intent": "commercial",
        "topic": "payments",
        "source_url": "https://example.org",
        "observed_at": "2026-12-11T10:00:00Z",
        "verification_status": "unreviewed",
    }
    assert "country must identify Nigeria for this dataset" in validate_search_record(record)


def test_market_record_requires_source_and_timestamp():
    errors = validate_market_record({
        "observation_id": "m-001",
        "country": "Nigeria",
        "asset_symbol": "USDT",
        "provider": "Example",
        "use_case": "off-ramp",
        "verification_status": "unreviewed",
    })
    assert any("source_url" in error for error in errors)
    assert any("observed_at" in error for error in errors)


def test_cngn_metric_rejects_other_asset():
    record = {
        "metric_id": "c-001",
        "asset_symbol": "USDT",
        "metric_name": "supply",
        "metric_value": 100,
        "unit": "token",
        "observed_at": "2026-12-11T10:00:00Z",
        "source_url": "https://example.org",
        "verification_status": "unreviewed",
    }
    assert "The initial baseline metrics file is reserved for cNGN; use the market dataset for other assets" in validate_metric_record(record)


def test_cngn_metric_accepts_symbol_case_insensitively():
    record = {
        "metric_id": "c-002",
        "asset_symbol": "cNGN",
        "metric_name": "circulating_supply",
        "metric_value": 100,
        "unit": "cNGN",
        "observed_at": "2026-12-11T10:00:00Z",
        "source_url": "https://example.org",
        "verification_status": "unreviewed",
    }
    assert validate_metric_record(record) == []
