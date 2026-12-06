"""The tables of a run, and where their computations run.

A source on the Platform is read once by the prelude and kept as a Parquet file of the work step.
A source on the researcher's machine stays there: the stage holds no copy. Every computation over
a table goes through ``ask``, which runs the calls of ``logos_tables.ops`` in the engine for the
first kind and as a runner job for the second, so both give the same answers. The workspace holds
aggregates only.

A text table keeps empty cells and tokens such as ``NA`` as text, because the data card lists them
as the file's missing codes. ``read_table`` returns the table with those cells missing, which is
what checks, quality, the recipe and the split count; ``read_raw`` returns the table as stored."""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Collection, Mapping
from io import BytesIO
from typing import Any

import pandas as pd
from logos_contract import TableAsk, TableCall, TableRecipe
from logos_engine import RunContext, StepError
from logos_engine.harness import Workspace
from logos_engine.harness.spec import WORK
from logos_tables.firewall import WITHHELD, answer_screened
from logos_tables.masks import as_missing
from logos_tables.recipe import kept_words
from logos_tables.split import split_copy_rule
from logos_tables.tiers import (
    MAX_BEFORE_UNSEAL,
    REFUSED_BEFORE_UNSEAL,
    refused_before_unseal,
    tier_of,
)

from logos_dataset import local, progress
from logos_dataset.workspace import (
    PRIMARY,
    columns_of,
    question_outcomes,
    question_rows,
    sources_of,
)

_KEPT = 4  # frames held in memory at once
_lock = threading.Lock()
_Key = tuple[str, str, tuple[tuple[str, tuple[str, ...]], ...]]  # run, source, kept words
_frames: OrderedDict[_Key, pd.DataFrame] = OrderedDict()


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


def read_table(
    ctx: RunContext, source_id: str, kept: Mapping[str, Collection[str]] | None = None
) -> pd.DataFrame:
    """The table of a source with empty cells and ``NA``-like tokens missing, except the words
    ``kept`` names per column (the recipe's ``keep_word_as_level`` steps). The frame is shared: a
    caller copies it before it changes it."""
    words = tuple(sorted((c, tuple(sorted(w))) for c, w in (kept or {}).items()))
    key = (ctx.run_id, source_id, words)
    with _lock:
        if key in _frames:
            _frames.move_to_end(key)
            return _frames[key]
    frame = as_missing(read_raw(ctx, source_id), kept)
    _remember(key, frame)
    return frame


def _remember(key: _Key, frame: pd.DataFrame) -> None:
    with _lock:
        _frames[key] = frame
        _frames.move_to_end(key)
        while len(_frames) > _KEPT:
            _frames.popitem(last=False)


class TableAnswerWithheld(StepError):
    """The output firewall withheld an answer about a table. The message names no cell."""

    def __init__(self, source_id: str):
        super().__init__(
            "TABLE_ANSWER_WITHHELD",
            f"The output firewall withheld an answer about source {source_id} because it broke a "
            "rule, so the stage cannot use it. Report this defect with the run id.",
        )


def call(op: str, **args: Any) -> TableCall:
    return TableCall(op=op, args=args)


def ask(
    ctx: RunContext,
    ws: Workspace,
    source_id: str,
    calls: list[TableCall],
    recipe: TableRecipe | None = None,
    split_mask_sha256: str | None = None,
) -> list[dict[str, Any]]:
    """The answers to ``calls`` over the table of ``source_id``, cleaned by ``recipe`` first when
    one is given. ``TableAnswerWithheld`` when the output firewall withheld one: inside a tool the
    engine returns it to the model as the result of the call. With ``split_mask_sha256`` a call
    that labels the rows otherwise than the stored mask does is refused, never redrawn."""
    answers = answered(ctx, ws, source_id, calls, recipe, split_mask_sha256)
    if any(is_withheld(a) for a in answers):
        raise TableAnswerWithheld(source_id)
    return answers


def answered(
    ctx: RunContext,
    ws: Workspace,
    source_id: str,
    calls: list[TableCall],
    recipe: TableRecipe | None = None,
    split_mask_sha256: str | None = None,
) -> list[dict[str, Any]]:
    """The answers of ``ask``, computed where the table is, with a withheld answer left in place
    for a caller that can go on without it."""
    source = next(s for s in sources_of(ws) if s["id"] == source_id)
    limit = ctx.settings.max_unpacked_bytes
    # a call that reads an outcome with another column outside the exploration rows is refused
    # before the table is read, for every outcome of the question; the gate of the computation
    # refuses it again for the first
    refused = refused_calls(ws, calls)
    asked = [c for c, no in zip(calls, refused, strict=True) if not no]
    answers: list[dict[str, Any]] = []
    if asked:
        outcomes, exposure = roles_of_question(ws)
        request = TableAsk(
            filename=source["filename"],
            max_unpacked_bytes=limit,
            recipe=recipe,
            calls=asked,
            outcome=outcomes[0] if outcomes else None,
            exposure=exposure,
            # once the primary table has a split, the values of every column are read on its
            # exploration rows: until the question names an outcome any column may be one
            split=run_split(ws) if source_id == PRIMARY else None,
            split_mask_sha256=split_mask_sha256,
        )
        operation = asked[0].op
        scanning = source_id == PRIMARY and operation in progress.SCAN_TASKS
        if scanning:
            progress.scan(ctx, operation, "running")
        try:
            with progress.reporting(ctx, operation):
                if source["location"] == "local":
                    answers = local.table(ctx, request)
                else:
                    # the answers a model may see pass the firewall of the runner; one that breaks a
                    # rule is withheld
                    kept = kept_words(recipe.steps) if recipe is not None else None
                    answers = answer_screened(read_table(ctx, source_id, kept), request)
        finally:
            if scanning:
                result = answers[0].get(operation) if answers else None
                progress.scan(
                    ctx, operation, "completed" if result is not None else "unavailable", result
                )
    found = iter(answers)
    return [{"error": REFUSED_BEFORE_UNSEAL} if no else next(found) for no in refused]


def run_split(ws: Workspace) -> dict[str, Any] | None:
    """The stored split of the primary table as ``TableAsk.split`` states it, seeded by the digest
    of its file; None while no split is stored. The outcomes are the ones the split was drawn with:
    the draw tells the copies by them, so any other list gives other rows."""
    split = ws.get("split")
    if not split or not split.get("fractions"):
        return None
    sha = next((s["sha256"] for s in sources_of(ws) if s["id"] == PRIMARY), None)
    if sha is None:
        return None
    return {
        "seed_sha256": sha,
        "fractions": split["fractions"],
        "unit_column": split.get("unit_column"),
        "outcomes": list(split.get("outcomes") or []),
        "copy_rule": split_copy_rule(split),
    }


def roles_of_question(ws: Workspace) -> tuple[list[str], str | None]:
    """The outcomes the question map names and the table has, and its first exposure: the roles
    every table job declares, so the gate that keeps an outcome unread before unseal decides. Before
    the question names an outcome there is none, and nothing is refused."""
    present = set(columns_of(ws))
    exposures = [
        r["column"] for r in question_rows(ws) if r["kind"] == "exposure" and r["column"] in present
    ]
    return question_outcomes(ws), (exposures[0] if exposures else None)


def reads_outcome(ws: Workspace, call: TableCall) -> bool:
    """Whether ``call`` reads an outcome of the question with another column, as the gate that
    keeps an outcome unread before unseal counts it (``logos_tables.tiers``)."""
    outcomes, exposure = roles_of_question(ws)
    return any(tier_of(call, outcome, exposure) > MAX_BEFORE_UNSEAL for outcome in outcomes)


def refused_calls(ws: Workspace, calls: list[TableCall]) -> list[bool]:
    """For each of ``calls``, whether the gate refuses it for an outcome of the question: it reads
    the outcome with another column, and not on the exploration rows alone."""
    refused = [False] * len(calls)
    if not calls:
        return refused
    outcomes, exposure = roles_of_question(ws)
    for outcome in outcomes:
        ask = TableAsk(filename="", calls=calls, outcome=outcome, exposure=exposure)
        refused = [a or b for a, b in zip(refused, refused_before_unseal(ask), strict=True)]
    return refused


def is_withheld(answer: dict[str, Any]) -> bool:
    return answer == {"error": WITHHELD}


def ask_one(
    ctx: RunContext,
    ws: Workspace,
    source_id: str,
    op: str,
    recipe: TableRecipe | None = None,
    **args: Any,
) -> dict[str, Any]:
    (found,) = ask(ctx, ws, source_id, [call(op, **args)], recipe)
    return found
