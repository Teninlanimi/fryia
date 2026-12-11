from scripts.score_nigeria_opportunities import cluster, score


def test_cluster_routes_conversion_and_merchant_queries():
    assert cluster("How can I convert USDT to naira cheaply?") == "off_ramp"
    assert cluster("How can a Nigerian business accept stablecoin payments?") == "merchant_acceptance"


def test_score_keeps_missing_ai_channel_out_of_denominator():
    search = [
        {"Search phrase": "convert USDT to naira", "cNGN in Google top 10?": "No"},
        {"Search phrase": "USDT to naira rate today", "cNGN in Google top 10?": "No"},
    ]
    ai = []
    rows = score(search, ai)
    row = next(r for r in rows if r["cluster"] == "off_ramp")
    assert row["search_gap_rate"] == 1.0
    assert row["ai_gap_rate"] == ""
    assert row["opportunity_score"] == 100.0
    assert row["score_type"] == "heuristic_not_prediction"


def test_score_combines_search_and_ai_gaps():
    search = [{"Search phrase": "accept stablecoin payments Nigeria",
               "cNGN in Google top 10?": "No"}]
    ai = [{"Question asked": "How can a Nigerian business accept stablecoin payments?",
           "Mentions cNGN?": "No"}]
    row = next(r for r in score(search, ai) if r["cluster"] == "merchant_acceptance")
    assert row["opportunity_score"] == 100.0
