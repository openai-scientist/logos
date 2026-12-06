import pytest

from management.core.errors import APIError
from management.research.writing_bank.client import JOURNALS_PATH, context_path, journal_path
from tests.fakes.writing_bank import KEY, FakeClock, FakeWritingBank, fixture

RELEASE = "/logos/v1/release"


@pytest.fixture
def bank():
    return FakeWritingBank()


@pytest.fixture
def clock():
    return FakeClock()


async def test_a_body_is_read_once_per_release_with_the_bearer_key(bank, clock):
    client = bank.client(clock=clock)
    first = await client.read(JOURNALS_PATH)
    again = await client.read(JOURNALS_PATH)
    assert first.body["items"] == fixture("journals.json")["items"] == again.body["items"]
    assert first.release == {
        "release": "2026.11.7",
        "date": "2026-11-21T05:10:35Z",
        "notes": fixture("release.json")["notes"],
        "includes_drafts": True,
        "content_hash": fixture("release.json")["contentHash"],
        "bank_commit": "unknown",
    }
    assert not first.stale and not again.stale
    assert bank.asked(JOURNALS_PATH) == 1 and bank.asked(RELEASE) == 1
    assert {request.headers["authorization"] for request in bank.requests} == {f"Bearer {KEY}"}


async def test_the_release_is_trusted_for_its_window_then_revalidated_by_etag(bank, clock):
    client = bank.client(ttl=600, clock=clock)
    await client.release()
    clock.advance(599)
    await client.release()
    assert bank.asked(RELEASE) == 1
    clock.advance(2)
    release, stale = await client.release()
    assert bank.asked(RELEASE) == 2 and not stale and release["release"] == "2026.11.7"
    first, second = bank.requests
    assert "if-none-match" not in first.headers
    assert second.headers["if-none-match"] == f'"{bank.release["contentHash"]}:{RELEASE}"'


async def test_a_new_release_drops_the_bodies_of_the_old_one(bank, clock):
    client = bank.client(ttl=600, clock=clock)
    await client.read(journal_path("jr.eswa"))
    bank.publish("2026.12.1")
    clock.advance(601)
    read = await client.read(journal_path("jr.eswa"))
    assert read.release["release"] == "2026.12.1" and read.body["release"] == "2026.12.1"
    assert bank.asked("/logos/v1/journals/jr.eswa") == 2


async def test_a_body_from_a_newer_release_moves_the_client_to_it(bank, clock):
    client = bank.client(ttl=600, clock=clock)
    await client.read(journal_path("jr.eswa"))
    bank.publish("2026.12.1")
    # Still inside the window, so the client does not know yet; the next new body tells it.
    read = await client.read(JOURNALS_PATH)
    assert read.release["release"] == "2026.12.1"
    assert client.known_release["release"] == "2026.12.1"
    again = await client.read(journal_path("jr.eswa"))
    assert again.body["release"] == "2026.12.1" and bank.asked("/logos/v1/journals/jr.eswa") == 2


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


async def test_a_failing_bank_is_asked_again_only_after_a_short_wait(bank, clock):
    client = bank.client(ttl=600, clock=clock)
    await client.release()
    bank.down = "refused"
    clock.advance(601)
    await client.release()
    asked = bank.asked(RELEASE)
    clock.advance(10)
    _, stale = await client.release()
    assert stale and bank.asked(RELEASE) == asked
    bank.down = None
    clock.advance(30)
    _, stale = await client.release()
    assert not stale and client.error is None and bank.asked(RELEASE) == asked + 1


async def test_a_bank_down_with_nothing_kept_is_unavailable(bank):
    bank.down = "timeout"
    with pytest.raises(APIError) as error:
        await bank.client().read(JOURNALS_PATH)
    assert error.value.status_code == 502 and error.value.code == "WRITING_BANK_UNAVAILABLE"
    assert "in time" in error.value.message and "Try again" in error.value.message


async def test_an_unknown_journal_is_not_found(bank):
    with pytest.raises(APIError) as error:
        await bank.client().read(journal_path("jr.unknown"))
    assert error.value.status_code == 404 and error.value.code == "WRITING_BANK_NOT_FOUND"


async def test_a_bank_without_the_platform_api_is_unavailable_not_missing(bank):
    client = bank.client()
    client.base_url = f"{client.base_url}/elsewhere"
    with pytest.raises(APIError) as error:
        await client.release()
    assert error.value.code == "WRITING_BANK_UNAVAILABLE"
    # Waiting does not bring the API, so the admin is told what to check instead.
    assert "WRITING_BANK_URL" in error.value.message
    assert "Try again" not in error.value.message


async def test_a_wrong_key_is_unavailable_and_never_echoed(bank):
    with pytest.raises(APIError) as error:
        await bank.client(key="wrong-key-value").read(JOURNALS_PATH)
    assert error.value.status_code == 502 and "refused the Platform's key" in error.value.message
    assert "wrong-key-value" not in error.value.message
    assert "WRITING_BANK_KEY" in error.value.message and "Try again" not in error.value.message


async def test_without_a_key_nothing_is_sent(bank):
    with pytest.raises(APIError) as error:
        await bank.client(key=None).read(JOURNALS_PATH)
    assert error.value.status_code == 503 and error.value.code == "WRITING_BANK_NOT_CONFIGURED"
    assert bank.requests == []
