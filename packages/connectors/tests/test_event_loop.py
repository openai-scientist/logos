"""The core holds nothing across event loops.

A runner creates one loop per job and throws it away, so anything the core cached on a loop — a
client, a pool, a lock — would work on the first job of a process and fail on the second. Two
separate ``asyncio.run`` calls prove it does not.
"""

import asyncio
import hashlib
from pathlib import Path

from fake_source import FakeRef, FakeSource

from logos_connectors.registry import kinds_for


async def _one_job(destination: Path) -> str:
    source = FakeSource()
    source.published_sha256 = hashlib.sha256(source.body).hexdigest()
    await source.check()
    await source.describe(FakeRef())
    async with source.fetch(FakeRef(), destination) as snapshot:
        return snapshot.manifest.checksum_state


def test_two_separate_loops_each_complete_a_whole_job(tmp_path):
    first = asyncio.run(_one_job(tmp_path / "first.csv"))
    second = asyncio.run(_one_job(tmp_path / "second.csv"))
    assert first == second == "verified"


def test_the_registry_is_readable_without_a_loop_at_all():
    """A caller deciding which kinds to offer is often synchronous code."""
    assert kinds_for("platform")
