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
from typing import Any, Literal

from logos_engine import RunContext
from logos_engine.narrate import add, narrate

from logos_dataset.names import ENGINE_KEY

PROGRESS = f"{ENGINE_KEY}.progress"
SCAN = f"{ENGINE_KEY}.scan"
SCAN_TASKS = {"quality": "profile", "screening": "screening"}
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
_VI_WORDS = {
    READING: "Đang đọc tệp và mô tả từng cột",
    DESCRIBING: "Đang nhờ mô hình viết ý nghĩa của các cột",
    "quality": "Đang đo chất lượng của từng cột",
    "missingness": "Đang tìm những con số bất thường trong các cột",
    "text_variants": "Đang tìm những ký tự lạ trong phần chữ",
    "screening": "Đang kiểm tra bảng xem có vấn đề gì không",
    "recipe": "Đang áp các bước làm sạch lên bảng",
    "complete": "Đang đếm số hàng mà câu hỏi dùng được",
    "checks": "Đang chạy các phép kiểm tra dữ liệu",
}
_VI_OTHER = "Đang tính trên bảng dữ liệu"
add(
    {
        "en": {
            f"{ENGINE_KEY}.progress.running": "{words}: {seconds} s so far.",
            f"{ENGINE_KEY}.progress.done": "{words}: done in {seconds} s.",
        },
        "vi": {
            f"{ENGINE_KEY}.progress.running": "{words}… đã {seconds} giây.",
            f"{ENGINE_KEY}.progress.done": "{words}: xong sau {seconds} giây.",
        },
    }
)


def _say(ctx: RunContext, task: str, state: str, started: float) -> None:
    seconds = int(time.monotonic() - started)
    words = _WORDS.get(task, _OTHER)
    summary = f"{words}: {seconds} s so far" if state == _RUNNING else f"{words}: {seconds} s"
    vi = getattr(ctx, "language", "en") == "vi"
    summary = narrate(
        ctx,
        f"{PROGRESS}.{'running' if state == _RUNNING else 'done'}",
        summary,
        words=(_VI_WORDS.get(task, _VI_OTHER) if vi else words),
        seconds=seconds,
    )
    ctx.emit(PROGRESS, {"task": task, "state": state, "seconds": seconds}, summary, check=False)


def scan(
    ctx: RunContext,
    operation: str,
    state: Literal["running", "completed", "unavailable"],
    result: dict[str, Any] | None = None,
) -> None:
    """Report a primary-table scan, without sending cell values or statistics."""
    task = SCAN_TASKS[operation]
    payload: dict[str, Any] = {"task": task, "state": state, "actor": "code"}
    if result is not None and operation == "quality":
        payload["columns"] = list(result["columns"])
    elif result is not None:
        payload["findings"] = [
            {"check_id": finding["check_id"], "columns": list(finding["columns"])}
            for finding in result["findings"]
        ]
    ctx.emit(SCAN, payload, check=False)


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
