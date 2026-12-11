from management.datasets import column_profile


def test_prefix_sample_never_claims_full_data(monkeypatch):
    monkeypatch.setattr(column_profile, "MAX_ROWS", 2)
    data = column_profile.summarize(
        b"id,value\n001,10\n002,20\n003,30\n", truncated=False, delimiter=",", total_rows=3
    )
    assert data["sample_rows"] == 2 and data["sampled"] is True
    identifier, value = data["columns"]
    assert identifier["kind"] == "categorical" and identifier["distinct_count"] == 2
    assert value["numeric"]["mean"] == 15
    assert sum(b["count"] for b in value["numeric"]["histogram"]) == 2


def test_extreme_numeric_values_do_not_produce_invalid_numbers():
    result = column_profile.summarize(
        b"value\n1e308\n1e308\n", truncated=False, delimiter=",", total_rows=2
    )
    assert result["columns"][0]["kind"] == "unknown"
    assert result["columns"][0]["numeric"] is None
