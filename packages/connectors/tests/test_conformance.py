"""One test suite every source kind runs against.

A kind is conformant when it answers the three verbs, keeps cell values out of its describe card,
and leaves a verifiable snapshot or nothing at all. New kinds join by adding a case to ``sources``,
so a kind cannot be added without being held to the same rules.
"""

import hashlib

import fake_repositories
import pytest
from fake_source import CANARY, FakeRef, FakeSource
from logos_contract.connectors import DescribeCard, SnapshotManifest

from logos_connectors.errors import ConnectorError
from logos_connectors.kinds import RecordRef
from logos_connectors.registry import KINDS

REPOSITORIES = sorted(fake_repositories.RECORD_ID)


@pytest.fixture(params=["fake", *REPOSITORIES])
def source(request):
    """Every kind the conformance suite covers. A real kind joins this list when it migrates."""
    if request.param == "fake":
        return FakeSource()
    return fake_repositories.source_for(request.param)


@pytest.fixture
def ref(source):
    """What to point the source at: the fake's own record, or that repository's record."""
    key = source.kind.key
    if key == "fake":
        return FakeRef()
    return RecordRef(record_id=fake_repositories.RECORD_ID[key])


async def test_check_connects(source):
    await source.check()


async def test_check_refuses_in_the_shared_vocabulary(ref):
    with pytest.raises(ConnectorError) as raised:
        await FakeSource(reachable=False).check()
    assert raised.value.reason == "unreachable"


async def test_describe_returns_a_card(source, ref):
    card = await source.describe(ref)
    assert isinstance(card, DescribeCard)
    assert card.source_kind == source.kind.key


async def test_a_card_carries_no_cell_value(source, ref):
    """The whitelist proved from the outside: the canary is in the data this source holds, and
    nothing a card can say about the data mentions it."""
    card = await source.describe(ref)
    assert CANARY not in card.model_dump_json()


async def test_fetch_stores_the_bytes_and_their_digest(source, ref, tmp_path):
    destination = tmp_path / "out.csv"
    async with source.fetch(ref, destination) as snapshot:
        assert destination.read_bytes()
        assert snapshot.size_bytes == destination.stat().st_size
        assert snapshot.sha256 == hashlib.sha256(destination.read_bytes()).hexdigest()
        assert isinstance(snapshot.manifest, SnapshotManifest)


async def test_a_source_publishing_no_digest_is_unverifiable_rather_than_refused(tmp_path):
    source = FakeSource(published_sha256=None)
    async with source.fetch(FakeRef(), tmp_path / "out.csv") as snapshot:
        assert snapshot.manifest.checksum_state == "unverifiable"


async def test_a_matching_digest_is_verified(tmp_path):
    source = FakeSource()
    source.published_sha256 = hashlib.sha256(source.body).hexdigest()
    async with source.fetch(FakeRef(), tmp_path / "out.csv") as snapshot:
        assert snapshot.manifest.checksum_state == "verified"
        assert snapshot.manifest.published_sha256 == source.published_sha256


async def test_a_mismatch_raises_and_leaves_no_file_behind(tmp_path):
    destination = tmp_path / "out.csv"
    source = FakeSource(published_sha256="b" * 64)
    with pytest.raises(ConnectorError) as raised:
        async with source.fetch(FakeRef(), destination):
            pass
    assert raised.value.reason == "checksum_mismatch"
    assert not destination.exists()


async def test_a_manifest_records_where_the_data_came_from(tmp_path):
    fake = FakeRef()
    async with FakeSource().fetch(fake, tmp_path / "out.csv") as snapshot:
        written = snapshot.manifest
    assert written.source_kind == "fake"
    assert written.record_id == fake.record_id
    assert written.resources[0].hash.startswith("sha256:")
    assert written.licence_class == "attribution"


async def test_every_message_is_fixed_text(source):
    """No driver or exception text from a source reaches a message, so none can echo a credential,
    a host name or a server banner."""
    from logos_connectors.errors import REASON_MESSAGES

    for reason, message in REASON_MESSAGES.items():
        assert ConnectorError(reason).message == message
        assert "{" not in message and "%" not in message


def test_a_registered_kind_declares_where_it_runs_and_what_it_needs():
    for key, kind in KINDS.items():
        assert kind.key == key
        assert kind.runs_on in ("platform", "node", "both")
        assert isinstance(kind.needs_credential, bool)
    assert KINDS["database"].runs_on == "both"
    # A Local Node signs in to Google itself and keeps the file; the Platform flow is unchanged.
    assert KINDS["google_sheets"].runs_on == "both"
    assert KINDS["google_drive"].runs_on == "both"
    assert KINDS["google"].runs_on == "platform"
