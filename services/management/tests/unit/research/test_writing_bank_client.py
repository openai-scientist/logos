import pytest

from management.core.errors import APIError
from management.research.writing_bank.client import JOURNALS_PATH, context_path, journal_path
from tests.fakes.writing_bank import FakeClock, FakeWritingBank


@pytest.fixture
def bank():
    return FakeWritingBank()


@pytest.fixture
def clock():
    return FakeClock()


@pytest.mark.parametrize("failure", ["refused", "timeout"])
async def test_a_bank_that_fails_after_a_success_serves_what_was_kept_as_stale(
    bank, clock, failure
):
    client = bank.client(ttl=600, clock=clock)
    path = context_path("jr.eswa", "pt.eswa.empirical")
    fresh = await client.read(path)
    bank.down = failure
    clock.advance(601)
    stale = await client.read(path)
    assert stale.stale and stale.body == fresh.body
    assert client.error.code == "WRITING_BANK_UNAVAILABLE"
    # A body never read before cannot be served.
    with pytest.raises(APIError) as missing:
        await client.read(journal_path("jr.eswa"))
    assert missing.value.status_code == 502 and missing.value.code == "WRITING_BANK_UNAVAILABLE"


async def test_a_wrong_key_is_unavailable_and_never_echoed(bank):
    with pytest.raises(APIError) as error:
        await bank.client(key="wrong-key-value").read(JOURNALS_PATH)
    assert error.value.status_code == 502 and "refused the Platform's key" in error.value.message
    assert "wrong-key-value" not in error.value.message
    assert "WRITING_BANK_KEY" in error.value.message and "Try again" not in error.value.message
