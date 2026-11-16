"""The ``table`` job: the computations the dataset stage asks for over a table that stays on the
researcher's machine, answered by ``logos_tables.ops`` so that a file gives the same answers
here as on the Platform. The firewall then checks every string of the answers against the
column names and level labels of the table (``logos_tables.firewall``)."""

from __future__ import annotations

from pathlib import Path

from logos_contract import JobRequest, JobResult
from logos_tables.firewall import TableNames, anchored, answer_gated, names_of
from logos_tables.masks import as_missing
from logos_tables.ops import stored
from logos_tables.reading import read_dataset
from logos_tables.recipe import kept_words

from logos_runner import __version__
from logos_runner.datasets import file_sha256


def table(request: JobRequest, path: Path) -> tuple[JobResult, TableNames]:
    """The answers to the request's calls over the file at ``path``, and the names the firewall
    may let through. An unreadable file raises ``TableError``."""
    ask = request.table
    if file_sha256(path) != request.snapshot_sha256:
        return JobResult(status="snapshot_changed", runner_version=__version__), TableNames()
    loaded = read_dataset(path, ask.filename, ask.max_unpacked_bytes)
    # the body of ``logos_tables.ops.answer``, with the frame kept for the level labels
    kept = kept_words(ask.recipe.steps) if ask.recipe is not None else None
    frame = as_missing(stored(loaded.frame), kept)
    ask = anchored(ask, request.snapshot_sha256)
    answers = answer_gated(frame, ask)
    result = JobResult(status="done", table=answers, runner_version=__version__)
    return result, names_of(frame, ask)
