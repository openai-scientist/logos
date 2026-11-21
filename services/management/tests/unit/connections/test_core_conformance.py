"""Every Platform connection kind answers the connector core's three verbs the same way.

The per-connector tests already drive real drivers. What this adds is the thing those cannot say:
that each kind, seen through the core, gives a card with no cell value in it, a snapshot with a
manifest, and failures in the shared vocabulary. A kind added to the registry without an answer to
all three fails here.
"""

import hashlib
from pathlib import Path

import pytest
from logos_connectors.errors import ConnectorError
from logos_connectors.registry import KINDS
from logos_contract.connectors import DescribeCard, SnapshotManifest

from management.connections.connectors.base import Column, QuerySource, TableSource
from management.connections.connectors.core_source import PlatformSource, SchemaRef
from tests.fakes import FakeConnectorFactory, FakeTable

#: A value a real source would hold in a cell. It must not reach a describe card.
CANARY = "canary-cell-value-0ff"

#: The kinds the Platform implements. Repositories are reached by the import path, not by a
#: saved connection, so they are not driven through this adapter.
CONNECTION_KINDS = sorted(
    key for key, kind in KINDS.items() if kind.family != "repository"
)

TABLE = TableSource(type="table", schema="public", name="people")
QUERY = QuerySource(type="query", sql=f"SELECT * FROM people WHERE note = '{CANARY}'")


async def _source(kind: str, **factory_fields) -> PlatformSource:
    factory = FakeConnectorFactory()
    factory.tables["public", "people"] = FakeTable(
        columns=[Column("name", "text"), Column("note", "text")],
        rows=[("ada", CANARY), ("grace", "plain")],
    )
    for name, value in factory_fields.items():
        setattr(factory, name, value)
    return PlatformSource(await factory(kind, {}, {}), kind)


@pytest.mark.parametrize("kind", CONNECTION_KINDS)
async def test_every_kind_answers_check(kind):
    await (await _source(kind)).check()


@pytest.mark.parametrize("kind", CONNECTION_KINDS)
async def test_every_kind_answers_describe_with_a_card(kind):
    card = await (await _source(kind)).describe(SchemaRef("public"))
    assert isinstance(card, DescribeCard)
    assert card.source_kind == kind
    assert [table.name for table in card.tables] == ["people"]
    assert [column.name for column in card.tables[0].columns] == ["name", "note"]


@pytest.mark.parametrize("kind", CONNECTION_KINDS)
async def test_no_card_carries_a_cell_value(kind):
    """Columns are read from metadata only, so there is no path here that reads a row. Asserted
    per kind rather than once, because a kind that read rows to describe itself would be the one
    place this breaks."""
    card = await (await _source(kind)).describe(SchemaRef("public"))
    assert CANARY not in card.model_dump_json()


@pytest.mark.parametrize("kind", CONNECTION_KINDS)
async def test_every_kind_answers_fetch_with_a_snapshot_and_a_manifest(kind, tmp_path: Path):
    destination = tmp_path / f"{kind}.csv"
    async with (await _source(kind)).fetch(TABLE, destination) as snapshot:
        assert isinstance(snapshot.manifest, SnapshotManifest)
        assert snapshot.sha256 == hashlib.sha256(destination.read_bytes()).hexdigest()
        assert snapshot.manifest.source_kind == kind
        # Nothing was published to compare against: the data is the answer to a request that did
        # not exist before it was made.
        assert snapshot.manifest.checksum_state == "unverifiable"
        assert b"ada" in destination.read_bytes()


async def test_a_fetched_query_is_recorded_by_digest_and_never_by_its_text(tmp_path: Path):
    """A query holds the values it filters on, so its text is a cell value by another name."""
    source = await _source("postgres")
    async with source.fetch(QUERY, tmp_path / "out.csv") as snapshot:
        written = snapshot.manifest.model_dump_json()
    assert CANARY not in written
    assert "SELECT" not in written
    assert snapshot.manifest.query_digest


async def test_a_failure_arrives_in_the_shared_vocabulary(tmp_path: Path):
    source = await _source("postgres", fail_with=ConnectorError("auth_failed"))
    with pytest.raises(ConnectorError) as raised:
        await source.check()
    assert raised.value.reason == "auth_failed"


async def test_a_kind_the_registry_does_not_know_is_refused_rather_than_guessed(tmp_path: Path):
    factory = FakeConnectorFactory()
    with pytest.raises(ConnectorError) as raised:
        PlatformSource(await factory("not_a_kind", {}, {}), "not_a_kind")
    assert raised.value.reason == "unsupported_source"
