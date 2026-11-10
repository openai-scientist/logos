import httpx
import pytest

from logos_discovery.sources.base import Hit
from logos_discovery.sources.openml import OpenML
from tests.conftest import fixture_json, json_response

SEARCH = "https://www.openml.org/es/data/data/_search"
CSV_OLD = "https://www.openml.org/data/get_csv/1798107/Census-Income.csv"
CSV_NEW = "https://www.openml.org/data/get_csv/22127097/marketing-income.csv"
API = "https://www.openml.org/api/v1/json/data"


def _search(make_client):
    client, seen = make_client(
        {
            SEARCH: json_response("openml/search.json"),
            CSV_OLD: httpx.Response(200, headers={"content-type": "text/plain"}, text='"V1"\n1\n'),
            CSV_NEW: httpx.Response(404, text="<!doctype html>"),
        }
    )
    hits = OpenML().search(client, "household income", 5)
    return {h.record_id: h for h in hits}, seen


def test_search_marks_a_dataset_with_a_csv_open(make_client):
    hits, seen = _search(make_client)
    census = hits["4535"]
    assert (census.source, census.repository, census.title) == (
        "openml",
        "OpenML",
        "Census-Income",
    )
    assert census.access == "open"
    assert census.license == "Public"
    assert census.doi is None
    assert (census.n_rows, census.n_columns) == (299285, 42)
    assert [(f.url, f.format, f.filename) for f in census.files] == [
        (CSV_OLD, "csv", "Census-Income.csv")
    ]
    assert seen[0].method == "POST"
    assert b'"size":5' in seen[0].content.replace(b" ", b"")


def test_search_marks_a_dataset_without_a_csv_manual(make_client):
    hit = _search(make_client)[0]["47588"]
    assert hit.access == "manual"
    assert hit.files == ()
    assert "ARFF" in (hit.access_note or "")


def test_enrich_adds_columns_and_counts(make_client):
    client, _ = make_client(
        {
            f"{API}/features/47588": json_response("openml/features.json"),
            f"{API}/qualities/47588": json_response("openml/qualities.json"),
        }
    )
    hit = Hit(
        source="openml", repository="OpenML", record_id="47588", doi=None, title="t",
        description="", source_url="u", access="manual", access_note=None, license=None,
        files=(), n_rows=None, n_columns=None, columns=(),
    )  # fmt: skip
    enriched = OpenML().enrich(client, hit)
    assert enriched.n_rows == 8993
    assert enriched.n_columns == 14
    first = fixture_json("openml/features.json")["data_features"]["feature"][0]
    assert enriched.columns[0].name == first["name"]
    assert enriched.columns[0].type == first["data_type"]
    assert enriched.columns[0].n_distinct == len(first["nominal_value"])
    assert enriched.columns[1].n_missing == 160


def test_enrich_skips_the_qualities_call_when_counts_are_known(make_client):
    hits, _ = _search(make_client)
    client, seen = make_client({f"{API}/features/4535": json_response("openml/features.json")})
    enriched = OpenML().enrich(client, hits["4535"])
    assert enriched.n_rows == 299285
    assert [r.url.path for r in seen] == ["/api/v1/json/data/features/4535"]


def test_a_failing_index_raises(make_client):
    client, _ = make_client({SEARCH: httpx.Response(500)})
    with pytest.raises(httpx.HTTPStatusError):
        OpenML().search(client, "income", 5)
