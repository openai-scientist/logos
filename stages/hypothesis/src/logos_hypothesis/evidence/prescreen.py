"""Screening that starts while a search round is still waiting for its slowest source.

A source that is limited (arXiv answers one request every three seconds, and a 429 adds waits)
holds the end of a round, and screening starts only at that end. The records the quick sources
returned can be read in the meantime. What a screener decides about a record does not depend on
which other records the round holds, so a decision made early is the decision made later; only
*which* records are screened depends on the whole round (the round cap and the order of the
queries' ranks), and that choice stays with ``screening._screen``, made on the whole round as
before. This module only fills a stored cache of first-screener decisions, keyed by the record,
a fingerprint of what the screener reads of it and the eligibility criteria it was judged by;
``_screen`` takes a decision from the cache where one is valid and asks the model for the rest.
A decision of a record the round does not select is never used. The cache is a workspace object,
so a rerun after a stop keeps it."""

from __future__ import annotations

import asyncio
import hashlib
from collections.abc import Mapping
from typing import Any

from logos_engine import BudgetExhausted, StageCapReached
from logos_engine.context import RunContext
from logos_engine.harness import Actor, Workspace
from logos_engine.harness.clock import remaining_repair_reason

from logos_hypothesis.evidence.models import Protocol, Record, ScreeningDecision
from logos_hypothesis.literature.dedup import deduplicate
from logos_hypothesis.literature.models import Paper, SearchReport

#: The workspace object: ``{record_id: {fingerprint, protocol_version, decision}}``.
CACHE = "screen_cache"


def fingerprint(record: Record) -> str:
    """What the screener reads of a record, as a short digest: a different abstract (another
    source's version of the same paper) is a different record to the cache."""
    text = f"{record.title}\n{record.abstract}"
    return hashlib.sha256(" ".join(text.split()).encode()).hexdigest()[:16]


def cached(ws: Workspace, protocol: Protocol, valid: set[int], records: list[Record]) -> dict:
    """The first-screener decision of each record that has one made against eligibility criteria
    ``protocol`` still holds (``valid`` versions) and for the same words of the record."""
    held = ws.get(CACHE) or {}
    found: dict[str, ScreeningDecision] = {}
    for record in records:
        entry = held.get(record.record_id)
        if (
            entry
            and entry["fingerprint"] == fingerprint(record)
            and entry["protocol_version"] in valid
        ):
            found[record.record_id] = ScreeningDecision.model_validate(entry["decision"])
    return found


class Prescreen:
    """Reads the records of the sources that answered while the others are still asked. ``add``
    takes one source's answers; ``finish`` waits for the readings under way. A reading that fails
    leaves its records to the round's own screening."""

    def __init__(self, ctx: RunContext, ws: Workspace, round_number: int) -> None:
        from logos_hypothesis.evidence.screening import valid_versions

        self._ctx, self._ws, self._round = ctx, ws, round_number
        self._protocol = Protocol.model_validate(ws.get("protocol"))
        self._valid = valid_versions(ws, self._protocol)
        self._ranked: dict[str, dict[str, list[Paper]]] = {}
        self._sent: set[str] = set()
        self._tasks: list[asyncio.Future[None]] = []
        self._gate = asyncio.Semaphore(ctx.settings.screening_concurrency)

    def add(self, source: str, answers: Mapping[str, list[Paper]]) -> None:
        """One source finished: its papers join the ones held, and the records of the round's
        first ``max_screened_per_round`` places, in the order the round would read them, that
        are not read yet start to be read."""
        from logos_hypothesis.evidence.screening import round_robin
        from logos_hypothesis.evidence.search import _new_records, query_ranks

        for query, papers in answers.items():
            self._ranked.setdefault(query, {})[source] = papers
        collected = [p for by in self._ranked.values() for papers in by.values() for p in papers]
        papers = deduplicate(p for p in collected if p.title.strip())
        known = self._ws.get("records") or []
        fresh = _new_records(papers, known, self._round)
        ranks = query_ranks(
            SearchReport(ranked=self._ranked), [r.model_dump(mode="json") for r in fresh]
        )
        order = round_robin(ranks, [r.record_id for r in fresh])
        room = self._ctx.settings.max_screened_per_round
        by_id = {r.record_id: r for r in fresh}
        held = self._ws.get(CACHE) or {}
        todo = [
            by_id[i]
            for i in order[:room]
            if i not in self._sent
            and not by_id[i].is_retracted
            and by_id[i].abstract.strip()
            and not self._current(held, by_id[i])
        ]
        self._sent.update(r.record_id for r in todo)
        size = self._ctx.settings.screening_batch
        for start in range(0, len(todo), size):
            batch = todo[start : start + size]
            self._tasks.append(asyncio.ensure_future(self._read(batch)))

    def _current(self, held: Mapping[str, Any], record: Record) -> bool:
        entry = held.get(record.record_id)
        return bool(
            entry
            and entry["fingerprint"] == fingerprint(record)
            and entry["protocol_version"] in self._valid
        )

    async def _read(self, batch: list[Record]) -> None:
        from logos_hypothesis.evidence.screening import FIRST_SYSTEM, _decide

        async with self._gate:
            if remaining_repair_reason():
                return
            name = (
                "prescreen-"
                + hashlib.sha256("".join(sorted(r.record_id for r in batch)).encode()).hexdigest()[
                    :12
                ]
            )
            try:
                got = await _decide(
                    self._ctx, name, "stage", FIRST_SYSTEM, self._protocol, batch, "first"
                )
            except (BudgetExhausted, StageCapReached):
                return
        if isinstance(got, str):
            return
        by_id = {r.record_id: r for r in batch}
        added = {
            d.record_id: {
                "fingerprint": fingerprint(by_id[d.record_id]),
                "protocol_version": self._protocol.version,
                "decision": d.model_dump(mode="json"),
            }
            for d in got
        }
        self._ws.update(CACHE, lambda held: {**(held or {}), **added}, Actor.code)

    async def finish(self) -> None:
        """Wait for the readings under way; none is left running after this."""
        try:
            await asyncio.gather(*self._tasks, return_exceptions=True)
        finally:
            self.cancel()

    def cancel(self) -> None:
        for task in self._tasks:
            if not task.done():
                task.cancel()


def start(ctx: RunContext, ws: Workspace, round_number: int) -> Prescreen | None:
    """The early reading of a round, or ``None`` before the protocol is locked."""
    raw = ws.get("protocol")
    if raw is None or not raw.get("locked"):
        return None
    return Prescreen(ctx, ws, round_number)
