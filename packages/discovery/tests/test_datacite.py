from dataclasses import replace

import httpx
import pytest

from logos_discovery.sources import SEARCH_SOURCES, resolve
from logos_discovery.sources.datacite import DataCite
from tests.conftest import json_response

API = "https://api.datacite.org/dois"
ZENODO = "https://zenodo.org/api/records/23587547"
ZENODO_CSV = "https://zenodo.org/api/records/23642614/files/us-employer-cost-2026-2027.csv/content"


def _search(make_client):
    client, seen = make_client({API: json_response("datacite/search.json")})
    hits = DataCite().search(client, "employer cost: hiring", 7)
    return {h.doi: h for h in hits}, seen


def test_search_normalizes_records_without_files(make_client):
    hits, seen = _search(make_client)
    hit = hits["10.5281/zenodo.23587547"]
    assert hit.source == "datacite"
    assert hit.repository == "Zenodo"
    assert hit.record_id == hit.doi
    assert hit.source_url == "https://zenodo.org/doi/10.5281/zenodo.23587547"
    assert hit.license == "cc-by-4.0"
    assert hit.access == "manual"  # never open without a file
    assert hit.files == ()
    params = seen[0].url.params
    assert params["resource-type-id"] == "dataset"
    assert params["page[size]"] == "7"
    assert ":" not in params["query"]


def test_zenodo_doi_resolves_to_its_csv_file(make_client):
    hits, _ = _search(make_client)
    client, seen = make_client(
        {
            ZENODO: httpx.Response(
                302, headers={"location": "https://zenodo.org/api/records/23642614"}
            ),
            "https://zenodo.org/api/records/23642614": json_response("zenodo/record.json"),
        }
    )
    hit = resolve(client, hits["10.5281/zenodo.23587547"])
    assert hit.source == "zenodo"
    assert hit.repository == "Zenodo"
    assert hit.record_id == "23642614"
    assert hit.access == "open"
    assert hit.license == "cc-by-4.0"
    assert [(f.url, f.format, f.filename, f.size_bytes) for f in hit.files] == [
        (ZENODO_CSV, "csv", "us-employer-cost-2026-2027.csv", 178965)
    ]
    assert len(seen) == 2


def test_icpsr_doi_becomes_a_manual_hit_with_a_note(make_client):
    hits, _ = _search(make_client)
    client, seen = make_client({})
    hit = resolve(client, hits["10.3886/e257805v1"])
    assert hit.access == "manual"
    assert hit.files == ()
    assert hit.source == "datacite"
    assert "ICPSR" in (hit.access_note or "")
    assert "data use agreement" in (hit.access_note or "")
    assert seen == []


def test_dataverse_doi_without_a_readable_file_is_manual_with_a_dataverse_note(make_client):
    hits, _ = _search(make_client)
    dataverse = replace(
        hits["10.5281/zenodo.23587547"],
        doi="10.7910/DVN/CD3KUL",
        repository="Harvard Dataverse",
        source_url="https://dataverse.harvard.edu/citation?persistentId=doi:10.7910/DVN/CD3KUL",
    )
    client, seen = make_client(
        {
            "https://dataverse.harvard.edu/api/datasets/:persistentId/versions/:latest-published": (
                httpx.Response(404, json={"status": "ERROR"})
            )
        }
    )
    hit = resolve(client, dataverse)
    assert hit.access == "manual"
    assert hit.files == ()
    assert hit.source == "datacite"
    assert "Harvard Dataverse" in (hit.access_note or "")
    assert "registration" not in (hit.access_note or "")
    assert seen[0].url.params["persistentId"] == "doi:10.7910/DVN/CD3KUL"


def test_dryad_doi_is_manual_because_downloads_need_an_account(make_client):
    hits, _ = _search(make_client)
    dryad = replace(
        hits["10.5281/zenodo.23587547"],
        doi="10.5061/dryad.866t1g24h",
        repository="Dryad",
        license=None,
    )
    client, _ = make_client(
        {
            "https://datadryad.org/api/v2/datasets/doi%3A10.5061%2Fdryad.866t1g24h": json_response(
                "dryad/dataset.json"
            )
        }
    )
    hit = resolve(client, dryad)
    assert (hit.source, hit.access, hit.files) == ("dryad", "manual", ())
    assert hit.license == "CC0-1.0"
    assert "account" in (hit.access_note or "")


def test_figshare_doi_with_only_a_zip_offers_the_zip_for_a_look_inside(make_client):
    hits, _ = _search(make_client)
    figshare = replace(
        hits["10.5281/zenodo.23587547"], doi="10.6084/m9.figshare.30540464.v3", license=None
    )
    client, seen = make_client(
        {
            "https://api.figshare.com/v2/articles/30540464/versions/3": json_response(
                "figshare/article.json"
            )
        }
    )
    hit = resolve(client, figshare)
    assert (hit.source, hit.record_id, hit.access) == ("figshare", "30540464", "open")
    assert [(f.filename, f.format) for f in hit.files] == [("data and code.zip", "zip")]
    assert hit.license == "CC BY 4.0"
    assert seen[0].url.path == "/v2/articles/30540464/versions/3"


def test_a_hit_from_a_direct_source_is_not_resolved_again(make_client):
    hits, _ = _search(make_client)
    direct = replace(hits["10.5281/zenodo.23587547"], source="zenodo")
    client, seen = make_client({})
    assert resolve(client, direct) is direct
    assert seen == []


def test_resolve_error_raises(make_client):
    hits, _ = _search(make_client)
    client, _ = make_client({ZENODO: httpx.Response(500)})
    with pytest.raises(httpx.HTTPStatusError):
        resolve(client, hits["10.5281/zenodo.23587547"])


def test_search_sources_cover_every_listed_installation_and_portal():
    keys = {s.key for s in SEARCH_SOURCES}
    assert {"datacite", "openml", "dataverse:dataverse.harvard.edu", "ckan:data.gov.au"} <= keys
    assert len(keys) == len(SEARCH_SOURCES)
