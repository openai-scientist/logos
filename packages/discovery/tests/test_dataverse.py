import httpx
import pytest

from logos_discovery.sources.dataverse import Dataverse, installations
from tests.conftest import fixture_text, json_response

HOST = "dataverse.harvard.edu"
SEARCH = f"https://{HOST}/api/search"
VERSION = f"https://{HOST}/api/datasets/:persistentId/versions/:latest-published"
OPEN_ID = "doi:10.7910/DVN/RRMO8B"
RESTRICTED_ID = "doi:10.7910/DVN/CD3KUL"
DDI = f"https://{HOST}/api/access/datafile/4171848/metadata/ddi"


def _routes(versions=None):
    versions = versions or {
        OPEN_ID: json_response("dataverse/version_open.json"),
        RESTRICTED_ID: json_response("dataverse/version_restricted.json"),
    }

    def version(request: httpx.Request) -> httpx.Response:
        return versions[request.url.params["persistentId"]]

    return {SEARCH: json_response("dataverse/search.json"), VERSION: version}


def _search(make_client, versions=None):
    client, _ = make_client(_routes(versions))
    return {h.record_id: h for h in Dataverse(HOST).search(client, "income", 5)}


def test_open_tabular_file_makes_an_open_hit(make_client):
    hit = _search(make_client)[OPEN_ID]
    assert hit.source == "dataverse"
    assert hit.repository == "Harvard Dataverse"
    assert hit.doi == "10.7910/DVN/RRMO8B"
    assert hit.source_url == "https://doi.org/10.7910/DVN/RRMO8B"
    assert hit.license == "CC0 1.0"
    assert hit.access == "open"
    assert hit.access_note is None
    assert len(hit.files) == 1  # the .Rmd file is not a table
    file = hit.files[0]
    assert file.url == f"https://{HOST}/api/access/datafile/4171848"
    assert file.format == "tsv"
    assert file.filename == "TabsFigs.tsv"
    assert file.size_bytes == 11523


def test_restricted_file_makes_a_manual_hit(make_client):
    hit = _search(make_client)[RESTRICTED_ID]
    assert hit.access == "manual"
    assert hit.files == ()
    assert "restricted" in (hit.access_note or "")
    assert "Harvard Dataverse" in (hit.access_note or "")


def test_dataset_hidden_from_anonymous_readers_is_left_out(make_client):
    versions = {
        OPEN_ID: json_response("dataverse/version_open.json"),
        RESTRICTED_ID: httpx.Response(404, json={"status": "ERROR"}),
    }
    assert list(_search(make_client, versions)) == [OPEN_ID]


def test_search_error_raises(make_client):
    client, _ = make_client({SEARCH: httpx.Response(500)})
    with pytest.raises(httpx.HTTPStatusError):
        Dataverse(HOST).search(client, "income", 5)


def test_version_error_raises(make_client):
    versions = {
        OPEN_ID: httpx.Response(500),
        RESTRICTED_ID: json_response("dataverse/version_restricted.json"),
    }
    client, _ = make_client(_routes(versions))
    with pytest.raises(httpx.HTTPStatusError):
        Dataverse(HOST).search(client, "income", 5)


def test_enrich_reads_the_ddi_variables_not_the_file(make_client):
    hit = _search(make_client)[OPEN_ID]
    client, seen = make_client({DDI: httpx.Response(200, text=fixture_text("dataverse/ddi.xml"))})
    enriched = Dataverse(HOST).enrich(client, hit)
    assert [c.name for c in enriched.columns] == ["country", "level", "betaF", "seF"]
    assert enriched.columns[0].type == "character"
    assert enriched.columns[2].type == "numeric"
    assert enriched.columns[2].n_missing == 57
    assert (enriched.n_rows, enriched.n_columns) == (193, 16)
    assert [r.url.path for r in seen] == ["/api/access/datafile/4171848/metadata/ddi"]


def test_enrich_keeps_a_hit_whose_file_has_no_ddi(make_client):
    hit = _search(make_client)[OPEN_ID]
    client, _ = make_client({DDI: httpx.Response(404)})
    assert Dataverse(HOST).enrich(client, hit) is hit


def test_enrich_refuses_xml_that_declares_a_doctype(make_client):
    hit = _search(make_client)[OPEN_ID]
    client, _ = make_client({DDI: httpx.Response(200, text="<!DOCTYPE x [<!ENTITY a 'b'>]><x/>")})
    assert Dataverse(HOST).enrich(client, hit) is hit


def test_one_source_per_installation():
    assert {s.host for s in installations()} == {
        "dataverse.harvard.edu",
        "borealisdata.ca",
        "dataverse.nl",
        "data.aussda.at",
    }
