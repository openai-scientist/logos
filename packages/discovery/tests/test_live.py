"""A check of the real sources, with no model: opt in with LOGOS_LIVE_DISCOVERY=1."""

import os

import httpx
import pytest

from logos_discovery.sources import OPEN_FORMATS, SEARCH_SOURCES, Hit, resolve
from logos_discovery.sources.base import TIMEOUT
from logos_discovery.sources.datacite import DataCite

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(
        os.environ.get("LOGOS_LIVE_DISCOVERY") != "1", reason="LOGOS_LIVE_DISCOVERY=1 is not set"
    ),
]

QUERY = "household income survey"


@pytest.fixture(scope="module")
def client():
    with httpx.Client(timeout=TIMEOUT) as http:
        yield http


@pytest.fixture(scope="module")
def hits(client) -> dict[str, list[Hit]]:
    found: dict[str, list[Hit]] = {}
    for source in SEARCH_SOURCES:
        try:
            found[source.key] = source.search(client, QUERY, 10)
        except httpx.HTTPError as error:
            print(f"{source.key}: {type(error).__name__}")
            found[source.key] = []
    return found


def test_datacite_returns_a_hit(hits):
    assert hits["datacite"]


def test_a_dataverse_installation_returns_a_hit(hits):
    counts = {key: len(found) for key, found in hits.items() if key.startswith("dataverse:")}
    print(counts)
    assert any(counts.values())


def test_some_hit_is_open_with_a_file_in_an_open_format(hits):
    open_hits = [
        hit
        for found in hits.values()
        for hit in found
        if hit.access == "open" and any(f.format in OPEN_FORMATS for f in hit.files)
    ]
    assert open_hits


def test_a_zenodo_doi_from_datacite_resolves(client):
    found = DataCite().search(client, "zenodo household survey csv", 25)
    zenodo = next((hit for hit in found if (hit.doi or "").startswith("10.5281/zenodo.")), None)
    if zenodo is None:
        pytest.skip("DataCite returned no 10.5281 (Zenodo) DOI for the query")
    resolved = resolve(client, zenodo)
    print(resolved.source, resolved.access, [f.filename for f in resolved.files])
    assert resolved.source == "zenodo"
    assert resolved.access in {"open", "manual"}
    assert resolved.record_id
