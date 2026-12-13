"""Time, tokens and money of the turns of one dataset, seen from the client.

A turn is one request of the bench; the time it waits for the simulated researcher is counted
apart and is not latency. Money is what the system's ``usage`` states, else the tokens at the
prices of ``BENCH_USD_PER_MTOK_INPUT`` and ``BENCH_USD_PER_MTOK_OUTPUT`` (and ``_CACHED``, the
input price when unset)."""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from typing import Any

from logos_eval.s1.key import BenchError

PRICES = {
    "input": "BENCH_USD_PER_MTOK_INPUT",
    "output": "BENCH_USD_PER_MTOK_OUTPUT",
    "cached": "BENCH_USD_PER_MTOK_CACHED",
}


def prices() -> dict[str, float]:
    missing = [PRICES[k] for k in ("input", "output") if not os.environ.get(PRICES[k])]
    if missing:
        raise BenchError(f"set {', '.join(missing)}: a run records the money it spent")
    found = {k: float(os.environ[v]) for k, v in PRICES.items() if os.environ.get(v)}
    found.setdefault("cached", found["input"])
    return found


class Turn:
    def __init__(self, clock: Callable[[], float]) -> None:
        self.clock = clock
        self.start = clock()
        self.waited = 0.0
        self.first_event: float | None = None
        self.first_token: float | None = None
        self.done: float | None = None
        self.stream = 0.0
        self.tools: dict[str, float] = {}
        self._token_span: list[float] = []
        self._wait_from: float | None = None

    def _now(self) -> float:
        return self.clock() - self.start - self.waited

    def event(self) -> None:
        if self.first_event is None:
            self.first_event = self._now()

    def token(self) -> None:
        self.event()
        now = self._now()
        if self.first_token is None:
            self.first_token = now
        self._token_span = [self._token_span[0] if self._token_span else now, now]

    def pause(self) -> None:
        """The answer stops streaming: the model's tokens so far are one span."""
        if self._token_span:
            self.stream += self._token_span[1] - self._token_span[0]
            self._token_span = []

    def tool(self, name: str, seconds: float) -> None:
        self.tools[name] = self.tools.get(name, 0.0) + seconds

    def wait(self) -> None:
        self.pause()
        self._wait_from = self.clock()

    def resume(self) -> None:
        if self._wait_from is not None:
            self.waited += self.clock() - self._wait_from
            self._wait_from = None

    def finish(self) -> None:
        self.pause()
        self.done = self._now()


class Meter:
    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self.clock = clock
        self.start = clock()
        self.turns: list[Turn] = []
        self.models: set[str] = set()
        self.tokens = {"input": 0, "output": 0, "cached": 0, "reasoning": 0}
        self.stated_usd: float | None = None
        self.errors = 0
        self.extra: dict[str, Any] = {}
        #: each turn's work as the platform measured it (``timing.worked_ms`` of its last
        #: ``usage``), by turn id: its waits for the researcher are not in it
        self.worked_ms: dict[str, float] = {}

    def turn(self) -> Turn:
        turn = Turn(self.clock)
        self.turns.append(turn)
        return turn

    def usage(self, usage: dict[str, Any]) -> None:
        """Add one ``usage`` event."""
        for kind in self.tokens:
            self.tokens[kind] += usage.get(f"{kind}_tokens") or 0
        if usage.get("cost_usd") is not None:
            self.stated_usd = (self.stated_usd or 0.0) + float(usage["cost_usd"])
        self.models.update(c["model"] for c in usage.get("calls") or [] if c.get("model"))
        worked = (usage.get("timing") or {}).get("worked_ms")
        if worked is not None and usage.get("turn_id"):
            # a resumed turn's usage holds the work of its earlier runs too: the last one counts
            self.worked_ms[str(usage["turn_id"])] = float(worked)

    def worked(self) -> float:
        """Seconds of work of every turn so far, waits for the researcher apart."""
        return sum(self.worked_ms.values()) / 1000

    def usd(self) -> float | None:
        if self.stated_usd is not None:
            return round(self.stated_usd, 6)
        try:
            price = prices()
        except BenchError:
            return None
        plain = self.tokens["input"] - self.tokens["cached"]
        money = (
            plain * price["input"]
            + self.tokens["cached"] * price["cached"]
            + self.tokens["output"] * price["output"]
        )
        return round(money / 1_000_000, 6)

    def summary(self) -> dict[str, Any]:
        def seconds(value: float | None) -> float | None:
            return None if value is None else round(value, 3)

        return {
            "models": sorted(self.models),
            "turns": [
                {
                    "first_event_s": seconds(t.first_event),
                    "first_token_s": seconds(t.first_token),
                    "done_s": seconds(t.done),
                    "stream_s": seconds(t.stream),
                    "waited_s": seconds(t.waited),
                    "tool_s": {name: seconds(s) for name, s in t.tools.items()},
                }
                for t in self.turns
            ],
            **{f"{kind}_tokens": n for kind, n in self.tokens.items()},
            "usd": self.usd(),
            "worked_s": round(self.worked(), 3),
            "errors": self.errors,
            "wall_s": seconds(self.clock() - self.start),
            **self.extra,
        }


class AdapterError(Exception):
    """A dataset that failed part-way, with what it had spent by then."""

    def __init__(self, message: str, run: dict[str, Any]) -> None:
        super().__init__(message)
        self.run = run
