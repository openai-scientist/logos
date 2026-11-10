"""What the stage says while code computes over a table or waits for a model to describe the
columns, so that a long wait is not silence.

A computation that ends within ``progress_every_seconds`` says nothing. A longer one says so at
that interval and once more when it ends, whether it worked or not. It runs inside a step or a
tool, where a pause would lose its work, so these events never pause the run."""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager

from logos_engine import RunContext

from logos_dataset.names import ENGINE_KEY

PROGRESS = f"{ENGINE_KEY}.progress"
READING = "reading"  # the task of reading a file and describing its columns
DESCRIBING = "describing"  # the task of a model writing what the columns mean
_RUNNING = "running"
_DONE = "done"
_WORDS = {
    READING: "Reading the file and describing its columns",
    DESCRIBING: "A model is writing what the columns mean",
    "quality": "Measuring the quality of each column",
    "missingness": "Looking for odd numbers in the columns",
    "text_variants": "Looking for odd characters in the text",
    "screening": "Checking the table for problems",
    "recipe": "Applying the cleaning steps to the table",
    "complete": "Counting the rows the question can use",
    "checks": "Running the data checks",
}
_OTHER = "Computing over the table"


def _say(ctx: RunContext, task: str, state: str, started: float) -> None:
    seconds = int(time.monotonic() - started)
    words = _WORDS.get(task, _OTHER)
    summary = f"{words}: {seconds} s so far" if state == _RUNNING else f"{words}: {seconds} s"
    ctx.emit(PROGRESS, {"task": task, "state": state, "seconds": seconds}, summary, check=False)


@contextmanager
def reporting(ctx: RunContext, task: str) -> Iterator[None]:
    """Around one computation: report it while it runs past the interval, and when it ends."""
    stop = threading.Event()
    started = time.monotonic()
    spoke = threading.Event()

    def report() -> None:
        while not stop.wait(ctx.settings.progress_every_seconds):
            spoke.set()
            _say(ctx, task, _RUNNING, started)

    reporter = threading.Thread(target=report, daemon=True)
    reporter.start()
    try:
        yield
    finally:
        stop.set()
        reporter.join()
        if spoke.is_set():
            _say(ctx, task, _DONE, started)
