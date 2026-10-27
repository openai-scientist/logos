"""The tables of a run. The prelude writes each source once as a Parquet file of the work step;
tools and guards read the frame back through ``read_table``. The workspace holds aggregates only.

A text table keeps empty cells and tokens such as ``NA`` as text, because the data card lists them
as the file's missing codes. ``read_table`` returns the table with those cells missing, which is
what checks, quality, the recipe and the split count; ``read_raw`` returns the table as stored."""

from __future__ import annotations

import threading
from collections import OrderedDict
from io import BytesIO

import pandas as pd
from logos_engine import RunContext, StepError
from logos_engine.harness.spec import WORK
from logos_tables.masks import MISSING_TOKENS

_KEPT = 4  # frames held in memory at once
_lock = threading.Lock()
_frames: OrderedDict[tuple[str, str], pd.DataFrame] = OrderedDict()


def stored_name(source_id: str) -> str:
    return f"tables.{source_id}.parquet"


def write_table(ctx: RunContext, source_id: str, frame: pd.DataFrame, filename: str) -> None:
    try:
        data = frame.to_parquet()
    except (ValueError, TypeError) as exc:  # pyarrow's ArrowInvalid and ArrowTypeError
        text = " ".join(str(exc).split())[:200]
        raise StepError(
            "VALIDATION_ERROR",
            f"The table in {filename} could not be stored: {text}. "
            "Check that each column holds one kind of value.",
        ) from None
    ctx.write(stored_name(source_id), data)


def read_raw(ctx: RunContext, source_id: str) -> pd.DataFrame:
    """The table as stored: every cell as the file gave it."""
    return pd.read_parquet(BytesIO(ctx.read_bytes(WORK, stored_name(source_id))))


def read_table(ctx: RunContext, source_id: str) -> pd.DataFrame:
    """The table of a source with empty cells and ``NA``-like tokens missing. The frame is
    shared: a caller copies it before it changes it."""
    key = (ctx.run_id, source_id)
    with _lock:
        if key in _frames:
            _frames.move_to_end(key)
            return _frames[key]
    frame = as_missing(read_raw(ctx, source_id))
    _remember(key, frame)
    return frame


def as_missing(frame: pd.DataFrame) -> pd.DataFrame:
    """``frame`` with every empty cell and every token of ``MISSING_TOKENS`` missing."""
    return frame.mask(frame.isin(["", *MISSING_TOKENS]))


def _remember(key: tuple[str, str], frame: pd.DataFrame) -> None:
    with _lock:
        _frames[key] = frame
        _frames.move_to_end(key)
        while len(_frames) > _KEPT:
            _frames.popitem(last=False)
