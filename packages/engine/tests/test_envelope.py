"""The envelope and the unseal through the Platform client against the FakePlatform."""

import itertools
import json
from datetime import UTC, datetime, timedelta

import pytest
from logos_contract import EnvelopeEntry, UnsealRequest, result_sha256

from logos_engine import EnvelopeRefused
from logos_engine.publish import PlatformClient
from logos_engine.testing import FakePlatform

LOCK = {"id": "lock-1", "version": 1, "spec_hash": "s" * 64}
PLAN = {
    "id": "plan-1",
    "version": 1,
    "hypotheses": [
        {"program": {"experiment_id": "H1-main"}},
        {"program": {"experiment_id": "H2-main"}},
    ],
}


def _clock():
    ticks = itertools.count()
    start = datetime(2026, 1, 1, tzinfo=UTC)
    return lambda: start + timedelta(seconds=next(ticks))


def _platform(clock=None) -> tuple[FakePlatform, PlatformClient]:
    platform = FakePlatform(clock=clock or _clock())
    platform.add_input("experiment_design.lock/v1", json.dumps(LOCK).encode(), "lock")
    platform.add_input("experiment_design.plan/v1", json.dumps(PLAN).encode(), "plan")
    client = PlatformClient(
        platform.callback_url, platform.service_key, transport=platform.transport, base_delay=0
    )
    return platform, client


def _entry(entry_id: str, kind: str = "confirmatory", lock_id: str = "lock-1") -> EnvelopeEntry:
    result = {"estimate": 0.5, "id": entry_id}
    return EnvelopeEntry(
        lock_id=lock_id,
        spec_hash="s" * 64,
        entry_id=entry_id,
        kind=kind,
        job_id="job-1",
        finished_at="2026-01-01T00:00:00.000000Z",
        result=result,
        result_sha256=result_sha256(result),
    )


def _unseal(lock_id: str = "lock-1") -> UnsealRequest:
    return UnsealRequest(
        lock_id=lock_id,
        spec_hash="s" * 64,
        entry_ids=["H1-main", "H2-main"],
        approved_by="auto",
        contract_status={},
    )


async def _post_main(client: PlatformClient) -> None:
    await client.post_envelope(_entry("H1-main"))
    await client.post_envelope(_entry("H2-main"))


async def test_a_post_returns_a_receipt_and_the_platform_keeps_the_entry():
    platform, client = _platform()
    receipt = await client.post_envelope(_entry("H1-main"))
    assert receipt.entry_id == "H1-main" and receipt.received_at.endswith("Z")
    assert platform.envelope["H1-main"].result == {"estimate": 0.5, "id": "H1-main"}


async def test_an_unseal_before_every_main_program_has_an_entry_names_the_missing_one():
    _, client = _platform()
    await client.post_envelope(_entry("H1-main"))
    with pytest.raises(EnvelopeRefused) as raised:
        await client.unseal(_unseal())
    assert raised.value.code == "ENTRIES_MISSING" and "H2-main" in raised.value.message


async def test_a_full_unseal_returns_every_entry_and_the_unseal_time():
    platform, client = _platform()
    await _post_main(client)
    await client.post_envelope(_entry("H1-fork-1", kind="robustness"))
    result = await client.unseal(_unseal())
    assert {e.entry_id for e in result.entries} == {"H1-main", "H2-main", "H1-fork-1"}
    assert result.unsealed_at > result.last_confirmatory_at
    assert result.last_confirmatory_at == platform.receipts["H2-main"]
    assert platform.unseal_log == [result]


async def test_a_post_after_the_unseal_is_closed():
    _, client = _platform()
    await _post_main(client)
    await client.unseal(_unseal())
    with pytest.raises(EnvelopeRefused) as raised:
        await client.post_envelope(_entry("H1-fork-1", kind="robustness"))
    assert raised.value.code == "ENVELOPE_CLOSED"


async def test_a_second_unseal_returns_the_same_result():
    platform, client = _platform()
    await _post_main(client)
    first = await client.unseal(_unseal())
    assert await client.unseal(_unseal()) == first
    assert len(platform.unseal_log) == 1


async def test_an_unknown_lock_is_refused_on_post_and_on_unseal():
    _, client = _platform()
    with pytest.raises(EnvelopeRefused) as raised:
        await client.post_envelope(_entry("H1-main", lock_id="other"))
    assert raised.value.code == "LOCK_UNKNOWN"
    with pytest.raises(EnvelopeRefused) as raised:
        await client.unseal(_unseal("other"))
    assert raised.value.code == "LOCK_UNKNOWN"


async def test_an_unseal_not_later_than_the_last_main_entry_is_too_early():
    frozen = datetime(2026, 1, 1, tzinfo=UTC)
    _, client = _platform(clock=lambda: frozen)
    await _post_main(client)
    with pytest.raises(EnvelopeRefused) as raised:
        await client.unseal(_unseal())
    assert raised.value.code == "UNSEAL_TOO_EARLY"
