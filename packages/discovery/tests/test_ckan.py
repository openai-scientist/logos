import httpx
import pytest

from logos_discovery.sources.ckan import portals
from tests.conftest import json_response

API_AU = "https://data.gov.au/data/api/3/action"


def _portal(host):
    return next(p for p in portals() if p.host == host)


def _search(make_client):
    client, _ = make_client({f"{API_AU}/package_search": json_response("ckan/search_au.json")})
    return {h.record_id: h for h in _portal("data.gov.au").search(client, "household income", 10)}


def test_csv_resource_on_the_portal_is_open(make_client):
    hit = _search(make_client)["e7074952-3c63-41f3-af14-7e82198a7dd6"]
    assert hit.source == "ckan"
    assert hit.repository == "data.gov.au"
    assert hit.title == "Vote Compass 2013 - Household Weekly Income"
    assert hit.access == "open"
    assert hit.access_note is None
    assert hit.source_url == "https://data.gov.au/dataset/vote-compass-2013-household-weekly-income"
    assert hit.license
    assert len(hit.files) == 1
    file = hit.files[0]
    assert file.format == "csv"  # declared "CSV"
    assert file.filename == "votecompassquestions.csv"
    assert file.url.startswith("https://data.gov.au/data/dataset/e7074952")


def test_dataset_with_only_a_pdf_is_dropped(make_client):
    hits = _search(make_client)
    assert not [h for h in hits.values() if h.source_url.endswith("nsw-fis_00302")]
    assert len(hits) == 2


def test_csv_on_a_host_outside_the_import_list_is_manual(make_client):
    hit = next(
        h for h in _search(make_client).values() if h.source_url.endswith("families-and-income")
    )
    assert hit.access == "manual"
    assert hit.files == ()
    assert "data.sa.gov.au" in (hit.access_note or "")


def test_enrich_reads_the_datastore_dictionary_not_a_row(make_client):
    hit = _search(make_client)["e7074952-3c63-41f3-af14-7e82198a7dd6"]
    client, seen = make_client(
        {
            f"{API_AU}/package_show": json_response("ckan/package_show.json"),
            f"{API_AU}/datastore_search": json_response("ckan/datastore_search.json"),
        }
    )
    enriched = _portal("data.gov.au").enrich(client, hit)
    assert [c.name for c in enriched.columns][:2] == ["Question", "Question_Text"]
    assert enriched.columns[0].type == "numeric"
    assert enriched.n_rows == 30
    assert enriched.n_columns == len(enriched.columns)
    store = next(r for r in seen if r.url.path.endswith("datastore_search"))
    assert store.url.params["limit"] == "0"


def test_enrich_of_a_hit_without_files_makes_no_request(make_client):
    hit = next(h for h in _search(make_client).values() if not h.files)
    client, seen = make_client({})
    assert _portal("data.gov.au").enrich(client, hit) is hit
    assert seen == []


def test_portal_error_raises(make_client):
    client, _ = make_client({f"{API_AU}/package_search": httpx.Response(500)})
    with pytest.raises(httpx.HTTPStatusError):
        _portal("data.gov.au").search(client, "income", 10)
