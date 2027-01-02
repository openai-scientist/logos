"""A possible missing-value code that only a few rows hold is asked about before the data move on.

The checks flag a run of nines above a column (999 in a count of 0 to 20) as a possible code from
``min_cell`` rows on (``suite``, ``end_sentinel``). Fewer rows raise no finding, yet three such
rows decide a model's error and a sealed confirmation. The checks stay as they are; here the
platform keeps the agent in the steps that decide what a cell means (``PHASES``) until it has
asked the researcher once, and, when they say it is a code, until a step empties it.

The value is found by that same rule, with the row count turned round. How many rows hold it is
never said, and no outcome column is read."""

from __future__ import annotations

import inspect
import logging
import re
from typing import Any
from uuid import UUID

import numpy as np
import pandas as pd
from logos_data.numeric_anomalies import NINES
from logos_dataset.cleaning import CleaningError
from logos_dataset.dictionary import extracts
from logos_dataset.profile import declared_mask
from logos_dataset.steps import apply_recipe

from management.workspace import ask
from management.workspace.data import service
from management.workspace.data.jobs import jobs_of
from management.workspace.record import Actor

logger = logging.getLogger(__name__)

MOVE = "propose_phase_change"
PHASES = ("diagnose", "treat")
IS_CODE = "It is a code for a missing value"
IS_VALUE = "It is a real value"
#: How often one turn is held back: a model that never asks must not leave the run stuck.
HELD_AT_MOST = 3

ASK_FIRST = (
    'the column "{column}" holds {value} in very few rows, apart from its other values: it may '
    "be a code for a missing value, and the automatic checks do not flag a code that few rows "
    'hold. Before you go to the next step, call ask_researcher (kind "fact", scope ["{column}"], '
    'name {value} in the question, options "{is_code}" and "{is_value}"). Do not write the '
    "question as text"
)
ASK_AGAIN = (
    'the researcher left the question "{question}" for later, and this is the last step that can '
    "still act on the answer: call ask_researcher with the same question now, before you go to "
    "the next step"
)
EMPTY_IT = (
    'the researcher said that {value} in "{column}" is a code for a missing value, and the data '
    "still hold it as a number: propose a to_missing step for it before you go to the next step"
)


def _names(text: str, value: str) -> bool:
    """Whether ``text`` names the number ``value`` on its own (999, not 9990 nor 1.999)."""
    return re.search(rf"(?<![\d.]){re.escape(value)}(?!\d|\.\d)", text) is not None


def _top_nines(column: pd.Series, p) -> str | None:
    """The run of nines above ``column`` that fewer than ``min_cell`` rows hold, or None."""
    numbers = pd.to_numeric(column, errors="coerce")
    numbers = numbers[np.isfinite(numbers.astype(float))].astype(float)
    distinct = np.sort(numbers.unique())
    if len(distinct) < 3:
        return None
    value, rest = float(distinct[-1]), distinct[:-1]
    if not value.is_integer() or value <= 0 or not NINES.match(str(int(value))):
        return None
    step = float(np.median(np.diff(rest)))
    apart = step > 0 and value - rest[-1] >= p.end_code_gap_steps * step
    return str(int(value)) if apart and int((numbers == value).sum()) < p.min_cell else None


def in_table(record) -> list[dict[str, Any]]:
    """The possible codes too few rows hold for a finding, in the table of the approved steps:
    ``{"column", "value", "emptying"}``. ``emptying``: a step to empty the column's codes was
    already proposed, whatever became of it. One a source document explains is left out."""
    work = service.cleaning(record)
    # the recipe is applied here: ``head`` would record a clean version
    frame = apply_recipe(work.frame, work.recipe(), work.protected)
    declared = work.ingested.readable.declared_missing
    explained = [e for e in extracts(record) if e.kind == "code"]
    found = []
    for column in frame.columns:
        cells = frame[column]
        if (
            column in work.protected
            or not (
                pd.api.types.is_numeric_dtype(cells)
                or pd.api.types.is_string_dtype(cells)
                or cells.dtype == object
            )
            or pd.api.types.is_bool_dtype(cells)
        ):
            continue
        if declared.get(column):
            cells = cells.mask(declared_mask(cells, declared[column]))
        value = _top_nines(cells, work.p)
        if value is None or any(
            column in e.columns and _names(f"{e.code} {e.content}", value) for e in explained
        ):
            continue
        emptying = any(s.kind == "to_missing" and column in s.columns for s in work.steps())
        found.append({"column": str(column), "value": value, "emptying": emptying})
    return found


def _says_code(answer: str | None) -> bool:
    """Whether the option chosen reads as "a code for a missing value", in the agent's words."""
    text = (answer or "").lower()
    named = "code" in text and "missing" in text
    return named and not re.search(r"\b(?:not|no|isn't)\b", text)


def _asked(rows: list[dict[str, Any]], column: str, value: str) -> list[str]:
    """The questions put to the researcher about ``value`` of ``column``, the last one last."""
    found = []
    for row in rows:
        if row["record"] != "approval.requested" or row.get("tool") != ask.ASK:
            continue
        put = row.get("arguments") or row
        words = " ".join(
            [str(put.get("question") or ""), str((put.get("context") or {}).get("seen") or "")]
            + [str(o.get("label") or "") for o in put.get("options") or []]
        )
        if _names(words, value) and (column in (put.get("scope") or []) or column in words):
            found.append(str(put.get("question") or ""))
    return found


async def reason(app_state, workspace_id: UUID, actor: Actor, phase: str) -> str | None:
    """Why the data may not move on from ``phase`` yet, or None. A question left for later is put
    once more in the last of ``PHASES``; left again, it holds nothing back."""
    found = await jobs_of(app_state).run(app_state, workspace_id, in_table, actor)
    if not found:
        return None
    rows = await ask.decisions(app_state, workspace_id)
    for item in found:
        if item["emptying"]:
            continue
        put = _asked(rows, item["column"], item["value"])
        if not put:
            return ASK_FIRST.format(**item, is_code=IS_CODE, is_value=IS_VALUE)
        answer = await ask.answer_given(app_state, workspace_id, put[-1])
        if _says_code(answer):
            return EMPTY_IT.format(**item)
        if phase == PHASES[-1] and len(put) == 1 and answer is None:
            if await ask.deferred_question(app_state, workspace_id, put[-1]) is not None:
                return ASK_AGAIN.format(question=put[-1])
    return None


def holding(app_state, workspace_id: UUID, actor: Actor, phase, blocked):
    """``blocked`` of a data turn, which also holds back the move to the next step while such a
    code is unasked. At most ``HELD_AT_MOST`` times, and never when it cannot be read."""
    held = 0

    async def check(name: str) -> str | None:
        nonlocal held
        if blocked is not None and (why := await blocked(name)):
            return why
        if name != MOVE or held >= HELD_AT_MOST:
            return None
        try:
            now = phase()
            now = await now if inspect.isawaitable(now) else now
            if now is None or now.key not in PHASES:
                return None
            why = await reason(app_state, workspace_id, actor, now.key)
        except CleaningError:
            return None  # no table yet
        except Exception:  # advice: never fail the turn over it
            logger.warning("reading codes that few rows hold failed", exc_info=True)
            return None
        if why is not None:
            held += 1
        return why

    return check
