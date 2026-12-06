"""The clock of a stage: its active time, the time its limits are counted in.

The active time is the wall time less the time a question waited for the researcher: a student who
thinks for a minute does not spend the stage's time. ``timing.summarize`` reads the same quantity
from the events of a run afterwards (there it keeps work that ran while a gate stood open; here,
while a run is going, every wait of a question is left out, since the harness of a stage asks one
question at a time and waits for it).

The host counts the seconds its questions waited (``RunContext.gate_wait_s``); a host that counts
none has every second active. The seconds earlier runs of the step spent carry over (``already``),
so a resumed stage does not start its limits again.
"""

import time
from collections.abc import Callable
from contextvars import ContextVar
from typing import Any

repair_limit: ContextVar[Callable[[bool], str] | None] = ContextVar("repair_limit", default=None)


def remaining_repair_reason(*, within_share: bool = True) -> str:
    """Why a nested batch should yield the current repair task, if its allowance is spent."""
    check = repair_limit.get()
    return check(within_share) if check is not None else ""


def gate_wait(ctx: Any) -> float:
    """The seconds the host's questions have waited for the researcher so far."""
    waited = getattr(ctx, "gate_wait_s", 0.0)
    return float(waited) if isinstance(waited, int | float) else 0.0


class StageClock:
    def __init__(
        self, ctx: Any, already: float = 0.0, now: Callable[[], float] = time.monotonic
    ) -> None:
        self._ctx = ctx
        self._now = now
        self._already = already
        self._start = now()
        self._gate_start = gate_wait(ctx)

    def active_s(self) -> float:
        """Seconds of active time, earlier runs of the step included."""
        waited = gate_wait(self._ctx) - self._gate_start
        return self._already + max(0.0, self._now() - self._start - waited)

    def over(self, limit: float | None) -> bool:
        """Whether ``limit`` seconds of active time are spent; no limit is never spent."""
        return limit is not None and self.active_s() >= limit
