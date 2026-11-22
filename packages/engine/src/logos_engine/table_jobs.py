"""How a stage runs a table job on the runner of the machine that holds the file, and how it keeps
the frames it reads itself.

``run_job`` sends one job and waits for it. A job that failed for a technical reason is sent once
more as a new job, because a rerun of the same job would find the same failure; one that timed out
while polling is not (no runner answered, so a second wait would only repeat the first). Every end
that is not ``done`` is a ``StepError`` with a code the Platform branches on and words that tell
the user what to do (``JobWords``: each stage names its own runner command and its own noun).

``FrameCache`` holds the last few frames a stage read, least recently used out first: a frame is
large and the machine small, so each stage says how many it may keep.

Compared with open-source designs: Prefect and Temporal retry a failed task a fixed number of times
with a backoff; here the one retry is of a job whose failure the runner reported, never of a
timeout, and the call limit of the run still bounds the wait.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Callable, Hashable
from dataclasses import dataclass
from typing import Any

from logos_contract import JobRequest, JobResult

from .context import RunContext, StepError

POLL_TIMEOUT = "timeout in poll"


@dataclass(frozen=True)
class JobWords:
    """What a stage tells the user when a table job does not finish."""

    #: The sentence that says how to start the runner, ending the message of an offline runner.
    start_runner: str
    #: The sentence for a file that changed after it was registered.
    register_again: str
    #: The start of the sentence for a job the runner could not compute, up to the reason.
    failed: str
    unsupported: str | None = None


def run_job(
    ctx: RunContext, request: JobRequest, timeout_seconds: int, words: JobWords
) -> JobResult:
    """The result of ``request`` on the runner; ``StepError`` when the job did not finish."""
    result = ctx.run_job_blocking(request, timeout_seconds=timeout_seconds)
    if result.status == "failed_technical" and result.error != POLL_TIMEOUT:
        result = ctx.run_job_blocking(request, timeout_seconds=timeout_seconds, fresh=True)
    if result.status == "done":
        return result
    if words.unsupported and result.status == "not_computed" and result.error == "unsupported":
        raise StepError("LOCAL_NODE_CAPABILITY", words.unsupported)
    if result.status == "snapshot_changed":
        raise StepError("DATASET_CHANGED", words.register_again)
    if result.error == POLL_TIMEOUT:
        raise StepError("RUNNER_OFFLINE", f"No runner answered in time. {words.start_runner}")
    raise StepError(
        "RUNNER_FAILED",
        f"{words.failed} ({result.error or 'no reason given'}). {words.start_runner}",
    )


def table_answers(result: JobResult, calls: int, words: JobWords) -> list[dict[str, Any]]:
    """The answers of a finished table job, one per call; ``StepError`` when one is missing."""
    if result.table is None or len(result.table) != calls:
        raise StepError(
            "RUNNER_FAILED", f"The runner sent no complete answer. {words.start_runner}"
        )
    return result.table


class FrameCache[V]:
    """The last ``size`` values read, least recently used out first; safe across threads."""

    def __init__(self, size: int) -> None:
        self._size = size
        self._lock = threading.Lock()
        self._held: OrderedDict[Hashable, V] = OrderedDict()

    def get(self, key: Hashable, load: Callable[[], V]) -> V:
        """The value held for ``key``, else what ``load`` reads (outside the lock, so a slow read
        never holds up another key)."""
        with self._lock:
            if key in self._held:
                self._held.move_to_end(key)
                return self._held[key]
        value = load()
        with self._lock:
            self._held[key] = value
            self._held.move_to_end(key)
            while len(self._held) > self._size:
                self._held.popitem(last=False)
        return value

    def __len__(self) -> int:
        return len(self._held)

    def __contains__(self, key: Hashable) -> bool:
        return key in self._held
