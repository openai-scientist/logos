"""The describe boundary, proved with a value that must not cross it, and with a control.

A describe card is a whitelist: it names the fields a source may say something in, and
``extra="forbid"`` refuses the rest. The claim worth defending is not that the card happens to be
clean, but that a card carrying a cell value cannot be built at all — and that the test which
checks this is capable of failing.

So each claim here is made twice: once against a source that behaves, and once against a source
that has been broken on purpose. A test that cannot fail proves nothing.
"""

import pytest
from fake_repositories import source_for
from fake_source import CANARY, ROWS, FakeRef, FakeSource
from logos_contract.connectors import DescribeCard
from pydantic import ValidationError

from logos_connectors.kinds import RecordRef


class LeakyCard(DescribeCard):
    """A card with a field that holds a value of the data. It exists only so the test that looks
    for a leak can be shown finding one."""

    sample: str


class LeakySource(FakeSource):
    """The boundary, broken on purpose: this source puts a cell value in its card."""

    async def describe(self, ref: FakeRef) -> LeakyCard:
        clean = await FakeSource.describe(self, ref)
        return LeakyCard(**clean.model_dump(), sample=CANARY)


def leaked(card: DescribeCard) -> bool:
    """What every canary assertion checks, named once so the control checks the same thing."""
    return CANARY in card.model_dump_json()


async def test_the_planted_value_is_really_in_the_data_the_source_holds():
    """Without this, the canary tests could pass against a source that holds no such value."""
    assert CANARY.encode() in ROWS


async def test_the_canary_never_appears_in_a_card():
    assert not leaked(await FakeSource().describe(FakeRef()))


async def test_the_positive_control_makes_the_canary_appear():
    """The same assertion, against a source that leaks: it finds the value, so it can fail."""
    assert leaked(await LeakySource().describe(FakeRef()))


async def test_breaking_the_boundary_deliberately_fails_the_canary_assertion():
    """The negative test, run against the broken source, fails. That is what makes it evidence."""
    card = await LeakySource().describe(FakeRef())
    with pytest.raises(AssertionError):
        assert not leaked(card)


def test_a_card_cannot_be_given_a_field_that_holds_a_value():
    """The whitelist is the mechanism, not a convention a careless source can step around."""
    with pytest.raises(ValidationError):
        DescribeCard(source_kind="fake", as_of="2026-01-01T00:00:00Z", sample=CANARY)


@pytest.mark.parametrize("key", ["zenodo", "figshare", "dryad", "openml", "dataverse", "ckan"])
async def test_no_repository_card_carries_a_value_of_its_file(key):
    """Each repository's file holds the canary; nothing a card says about the record mentions it,
    because reading the record and reading the file are different calls."""
    card = await source_for(key).describe(RecordRef(record_id=_record(key)))
    assert not leaked(card)
    assert card.files, "a card with no file would pass this test for the wrong reason"


def _record(key: str) -> str:
    from fake_repositories import RECORD_ID

    return RECORD_ID[key]
