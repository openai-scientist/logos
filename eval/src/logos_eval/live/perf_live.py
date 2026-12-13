"""The live client that also keeps the stamped events of every turn (``trust.perf`` turns them
into the ``run`` block). It reads and never changes what the platform is asked."""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from typing import Any

import httpx

from logos_eval.live.platform import Live, Refusal
from logos_eval.trust.perf import ANSWERED, WAITING, Stamped, phase_blocks, run_block, turn_block


class PerfLive(Live):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.t0 = self.meter.clock()
        self.stamped: dict[str, list[Stamped]] = {}
        self.requested: dict[str, float] = {}
        self.order: list[str] = []
        self.progressed: list[tuple[float, list[dict[str, Any]]]] = []
        self.api_errors = 0
        self._turn_id = ""
        self._seen_seq: set[tuple[str, Any]] = set()

    def now(self) -> float:
        return self.meter.clock() - self.t0

    async def _follow(
        self, events, turn, session, dataset, turn_id, asked, *, pending=None
    ) -> None:
        self._turn_id = turn_id
        if turn_id not in self.requested:
            self.order.append(turn_id)
            self.requested[turn_id] = turn.start - self.t0
            self.stamped[turn_id] = []
        await super()._follow(
            self._stamping(events, turn_id), turn, session, dataset, turn_id, asked, pending=pending
        )

    async def _stamping(self, events, turn_id: str):
        async for sse in events:
            if sse.event in ("record", "delta"):
                body = sse.json()
                payload = body.get("payload") or body
                if payload.get("turn_id") == turn_id:
                    key = (str(body.get("workspace_id")), body.get("seq"))
                    if body.get("seq") is None or key not in self._seen_seq:
                        self._seen_seq.add(key)
                        self.stamped[turn_id].append((self.now(), payload))
            yield sse

    async def decide(self, session: str, decisions: list[dict[str, Any]]) -> None:
        if self._turn_id:
            self.stamped[self._turn_id].append((self.now(), {"type": ANSWERED}))
        await super().decide(session, decisions)

    async def progress(self) -> list[dict[str, Any]]:
        phases = await super().progress()
        if phases:
            self.progressed.append((self.now(), phases))
        return phases

    # An API error is a 5xx or a call that never answered. A 4xx is a refusal the run may expect.
    async def call(self, method: str, path: str, **body: Any) -> Any:
        try:
            return await super().call(method, path, **body)
        except Refusal as error:
            self.api_errors += error.status >= 500
            raise
        except httpx.TransportError:
            self.api_errors += 1
            raise

    async def get(self, path: str, **params: Any) -> Any:
        try:
            return await super().get(path, **params)
        except httpx.HTTPStatusError as error:
            self.api_errors += error.response.status_code >= 500
            raise
        except httpx.TransportError:
            self.api_errors += 1
            raise

    async def post(self, path: str, **body: Any) -> Any:
        try:
            return await super().post(path, **body)
        except httpx.HTTPStatusError as error:
            self.api_errors += error.response.status_code >= 500
            raise
        except httpx.TransportError:
            self.api_errors += 1
            raise

    def turns(self, price: dict[str, float] | None = None) -> list[dict[str, Any]]:
        return [
            turn_block(tid, self.requested[tid], self.stamped[tid], price) for tid in self.order
        ]

    def waits(self) -> list[tuple[float, float]]:
        """Where each turn waited for the person, in the run's own time."""
        spans = []
        for stamps in self.stamped.values():
            since = None
            for t, payload in stamps:
                if since is not None:
                    spans.append((since, t))
                    since = None
                if payload.get("type") == "turn.finished" and payload.get("status") in WAITING:
                    since = t
        return spans

    def block(
        self,
        started_at: datetime,
        outcome: str,
        price: dict[str, float] | None = None,
        diagnostic: bool = False,
        reproduce: dict[str, Any] | None = None,
        clock: Callable[[], float] | None = None,
    ) -> dict[str, Any]:
        return run_block(
            started_at,
            (clock or self.now)(),
            self.turns(price),
            phase_blocks(self.progressed, self.waits()),
            outcome,
            api_errors=self.api_errors,
            models=self.meter.models,
            reproduce=reproduce,
            diagnostic=diagnostic,
        )
