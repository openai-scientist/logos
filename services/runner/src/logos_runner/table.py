"""The ``table`` job: the computations the dataset stage asks for over a table that stays on the
researcher's machine, answered by ``logos_tables.ops`` so that a file gives the same answers
here as on the Platform. The firewall then checks every string of the answers against the
column names and level labels this module collects."""

from __future__ import annotations

import contextlib
from pathlib import Path

import pandas as pd
from logos_contract import JobRequest, JobResult
from logos_contract.jobs import TableAsk
from logos_tables.harmonise import normalise_text
from logos_tables.masks import as_missing
from logos_tables.ops import answer_calls, cleaned, stored
from logos_tables.reading import read_dataset
from logos_tables.recipe import RecipeError

from logos_runner import __version__
from logos_runner.datasets import file_sha256
from logos_runner.firewall import TableNames

DEFAULT_MIN_CELL = 5


def _min_cell(ask: TableAsk) -> int:
    """The largest ``min_cell`` among the calls, never below ``DEFAULT_MIN_CELL``: a request may
    raise the floor a level label needs, never lower it."""
    found = [
        call.args["min_cell"]
        for call in ask.calls
        if isinstance(call.args.get("min_cell"), int)
        and not isinstance(call.args["min_cell"], bool)
    ]
    return max([DEFAULT_MIN_CELL, *found])


def _levels(frame: pd.DataFrame, min_cell: int) -> set[str]:
    """Labels that at least ``min_cell`` rows of one column have: the cell text, its normalised
    text, and the normalised text of each ``;``-separated part."""
    labels: set[str] = set()
    for column in frame.columns:
        cells = frame[column].dropna().astype(str).value_counts()
        parts: dict[str, int] = {}
        for cell, n in cells.items():
            if n >= min_cell:
                labels.update((cell, normalise_text(cell)))
            for part in cell.split(";"):
                text = normalise_text(part)
                if text:
                    parts[text] = parts.get(text, 0) + int(n)
        labels.update(text for text, n in parts.items() if n >= min_cell)
    return labels


def table(request: JobRequest, path: Path) -> tuple[JobResult, TableNames]:
    """The answers to the request's calls over the file at ``path``, and the names the firewall
    may let through. An unreadable file raises ``TableError``."""
    ask = request.table
    if file_sha256(path) != request.snapshot_sha256:
        return JobResult(status="snapshot_changed", runner_version=__version__), TableNames()
    loaded = read_dataset(path, ask.filename, ask.max_unpacked_bytes)
    # the body of ``logos_tables.ops.answer``, with the frame kept for the level labels
    frame = as_missing(stored(loaded.frame))
    answers = answer_calls(frame, ask.calls, ask.recipe)
    min_cell = _min_cell(ask)
    columns = {str(c) for c in frame.columns}
    # only ``missingness`` and ``relations`` name levels; the other operations need no label
    labelled = any(call.op in ("missingness", "relations") for call in ask.calls)
    levels = _levels(frame, min_cell) if labelled else set()
    if labelled and ask.recipe is not None:
        # a recipe that cannot apply answers every call with its error; no label is shown
        with contextlib.suppress(RecipeError):
            levels |= _levels(cleaned(frame, ask.recipe), min_cell)
    result = JobResult(status="done", table=answers, runner_version=__version__)
    return result, TableNames(frozenset(columns), frozenset(levels))
