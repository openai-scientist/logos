"""What each public repository's reader makes of its own API, and what a fetch of it is held to.

The conformance suite proves every kind answers the three verbs. These tests prove the readers
read the right fields: that a digest a repository publishes is actually compared, that a file in a
format a dataset cannot arrive in is left out, and that a refusal says why in the shared words.
"""

import httpx
import pytest
from fake_repositories import (
    BODY,
    CANONICAL,
    HOST,
    MD5,
    RECORD_ID,
    SHA256,
    TITLE,
    source_for,
)

from logos_connectors.errors import ConnectorError
from logos_connectors.kinds import CKAN_PORTALS, DATAVERSE_HOSTS, RecordRef, repository
from logos_connectors.registry import KINDS

REPOSITORIES = sorted(RECORD_ID)


def _ref(key: str) -> RecordRef:
    return RecordRef(record_id=RECORD_ID[key])


def test_every_repository_kind_of_the_registry_has_a_reader():
    """A kind the registry offers and nothing implements is a route that answers at the first
    request and fails at the second."""
    listed = sorted(key for key, kind in KINDS.items() if kind.family == "repository")
    assert listed == REPOSITORIES


@pytest.mark.parametrize("key", REPOSITORIES)
async def test_a_card_names_the_record_and_its_readable_file(key):
    card = await source_for(key).describe(_ref(key))
    assert card.source_kind == key
    assert card.title == TITLE[key]
    assert [file.filename for file in card.files] == ["wages.csv"]
    assert card.files[0].format == "csv"


@pytest.mark.parametrize("key", REPOSITORIES)
async def test_a_fetch_is_verified_against_the_digest_the_repository_publishes(key, tmp_path):
    """OpenML generates its csv and publishes no digest for it, so it is unverifiable by nature;
    every other repository states one, and a stored file that matched it says so."""
    destination = tmp_path / "wages.csv"
    async with source_for(key).fetch(_ref(key), destination) as snapshot:
        assert destination.read_bytes() == BODY
        expected = "unverifiable" if key == "openml" else "verified"
        assert snapshot.manifest.checksum_state == expected
        assert snapshot.manifest.record_id == CANONICAL[key]
        assert (tmp_path / "datapackage.json").exists()


@pytest.mark.parametrize("key", REPOSITORIES)
async def test_the_terms_of_the_record_reach_the_manifest(key):
    card = await source_for(key).describe(_ref(key))
    assert card.licence is not None
    assert card.licence_class in ("open", "attribution", "no_redistribution", "unknown")


async def test_a_zenodo_md5_is_carried_as_md5_and_a_dataverse_sha256_as_sha256():
    """Which digest a repository publishes decides which one a fetch can be held to."""
    zenodo = (await source_for("zenodo").describe(_ref("zenodo"))).files[0]
    dataverse = (await source_for("dataverse").describe(_ref("dataverse"))).files[0]
    assert (zenodo.published_md5, zenodo.published_sha256) == (MD5, None)
    assert (dataverse.published_sha256, dataverse.published_md5) == (SHA256, None)


async def test_a_file_only_linked_to_or_restricted_is_not_offered():
    """Figshare's link-only entry and Dataverse's restricted file are both unreadable; a card
    that listed them would offer a fetch that cannot succeed."""
    figshare = await source_for("figshare").describe(_ref("figshare"))
    dataverse = await source_for("dataverse").describe(_ref("dataverse"))
    assert [f.filename for f in figshare.files] == ["wages.csv"]
    assert "secret.csv" not in [f.filename for f in dataverse.files]


async def test_a_readme_beside_the_data_is_left_out():
    card = await source_for("zenodo").describe(_ref("zenodo"))
    assert [f.filename for f in card.files] == ["wages.csv"]


async def test_a_named_file_that_is_not_in_the_record_is_refused_rather_than_guessed(tmp_path):
    source = source_for("zenodo")
    with pytest.raises(ConnectorError) as raised:
        async with source.fetch(
            RecordRef(record_id=RECORD_ID["zenodo"], filename="other.csv"), tmp_path / "x.csv"
        ):
            pass
    assert raised.value.reason == "source_not_found"


@pytest.mark.parametrize(
    ("status", "reason"),
    [(401, "permission_denied"), (403, "permission_denied"), (404, "source_not_found"),
     (429, "rate_limited"), (500, "unreachable")],
)
async def test_a_status_becomes_one_reason_of_the_shared_vocabulary(status, reason):
    client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(status))
    )
    with pytest.raises(ConnectorError) as raised:
        await repository("zenodo", client).describe(_ref("zenodo"))
    assert raised.value.reason == reason


async def test_a_record_the_repository_restricts_is_refused_before_any_download():
    restricted = {
        "id": 1,
        "metadata": {"access_right": "restricted", "title": "t"},
        "files": [],
    }
    client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=restricted))
    )
    with pytest.raises(ConnectorError) as raised:
        await repository("zenodo", client).describe(RecordRef(record_id="1"))
    assert raised.value.reason == "permission_denied"


async def test_a_payload_that_is_not_a_record_is_malformed_rather_than_empty():
    client = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(200, json=["not", "a record"]))
    )
    with pytest.raises(ConnectorError) as raised:
        await repository("openml", client).describe(RecordRef(record_id="1"))
    assert raised.value.reason == "source_malformed"


def test_a_host_this_core_does_not_read_is_refused_at_construction():
    """A connector pointed at an address nobody checked is worse than no connector."""
    client = httpx.AsyncClient()
    for key, host in (("ckan", "example.org"), ("dataverse", "example.org")):
        with pytest.raises(ConnectorError) as raised:
            repository(key, client, host=host)
        assert raised.value.reason == "host_not_allowed"


def test_the_installations_each_multi_host_kind_reads_are_named():
    assert HOST["ckan"] in CKAN_PORTALS
    assert HOST["dataverse"] in DATAVERSE_HOSTS


def test_an_unregistered_key_is_unsupported():
    with pytest.raises(ConnectorError) as raised:
        repository("osf", httpx.AsyncClient())
    assert raised.value.reason == "unsupported_source"
