"""The four ways to answer a task, cheapest first: code, one call, an agent, an agent with the
documents.

A model sees what the dataset stage lets a model see: a column name, the share of cells that are
empty and the levels of a category that have at least ``min_cell`` rows. It never sees a data row.
Only the last arm can read the questionnaire (``read_document``). A model reaches the arms through
``Model``; this build ships no client, so a run with a model needs an adapter written by the caller.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import pandas as pd
from logos_engine.agent import Reply

from logos_eval.agent_investigation.schema import Row
from logos_eval.agent_investigation.tasks import Task

ARMS = ("code", "single", "agent", "agent_docs")
MAX_TURNS = 6
MAX_RESULT_CHARS = 4000
MIN_CELL = 5
MAX_LEVELS = 8
CHARS_PER_TOKEN = 4  # the estimate of a text with no usage report

SYSTEM = (
    "You help a student understand a survey table. You answer one question about what a column "
    "means. You never see data rows. Choose exactly one of the options, or null when what you "
    "were given does not settle the question. A wrong answer costs more than no answer."
)


class Model(Protocol):
    """What an arm needs from a model: a chat turn, with tools for the agent arms."""

    def complete(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None
    ) -> Reply: ...


@dataclass(frozen=True)
class Outcome:
    choice: str | None  # None: the arm gave no answer
    tokens: int = 0
    calls: int = 0
    invalid: bool = False  # the arm named something that is not an option
    reason: str = ""


Arm = Callable[[Task], Outcome]


def table_views(path: Path, columns: Iterable[str], min_cell: int = MIN_CELL) -> dict[str, Any]:
    """The view of each column of ``columns`` in the CSV at ``path``, made by code: the share of
    empty cells and the levels with at least ``min_cell`` rows. A column the file lacks says so."""
    wanted = list(dict.fromkeys(columns))
    header = list(pd.read_csv(path, nrows=0).columns)
    present = [c for c in wanted if c in header]
    frame = pd.read_csv(path, usecols=present, dtype=str, keep_default_na=False, na_values=[""])
    views: dict[str, Any] = {c: {"column": c, "in_table": False} for c in wanted}
    for column in present:
        values = frame[column]
        counts = values.value_counts()
        levels = counts[counts >= min_cell]
        view: dict[str, Any] = {
            "column": column,
            "in_table": True,
            "rows": len(values),
            "share_empty": round(float(values.isna().mean()), 3),
            "distinct": int(counts.size),
        }
        if counts.size <= 50:  # a column with many values is text or a number: no level list
            view["levels"] = {str(k): int(v) for k, v in levels.head(MAX_LEVELS).items()}
        views[column] = view
    return views


def _bare(column: str) -> dict[str, Any]:
    return {"column": column}


def code_answer(task: Task) -> Outcome:
    """Plain code: the name of a column and a default reading, no model."""
    choice: str | None = None
    if task.kind == "same_question":
        a, b = (c.rsplit("_", 1) for c in task.columns)
        choice = "yes" if len(a) == 2 and len(b) == 2 and a[0] == b[0] else "no"
    elif task.kind == "blank_meaning" and "unknown" in task.options:
        choice = "unknown"  # the stage's default reading of an empty cell
    return Outcome(choice=choice, reason="code")


def _user(task: Task, views: dict[str, Any]) -> str:
    shown = {c: views.get(c, _bare(c)) for c in task.columns}
    return json.dumps(
        {"question": task.question, "options": task.options, "columns": shown}, indent=1
    )


def _spec(name: str, description: str, properties: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": list(properties),
            },
        },
    }


_COLUMN = {"column": {"type": "string"}}
_TOOLS = {
    "column_view": _spec(
        "column_view", "What code measured on a column: share of empty cells and levels.", _COLUMN
    ),
    "read_document": _spec(
        "read_document", "The wording of the questionnaire for a column.", _COLUMN
    ),
    "answer": _spec(
        "answer",
        "Give the final answer: one of the options, or null.",
        {"choice": {"type": ["string", "null"]}},
    ),
}


def _tokens(reply: Reply, sent: list[dict[str, Any]]) -> int:
    if reply.usage is not None:
        return reply.usage.input_tokens + reply.usage.output_tokens
    text = json.dumps(sent) + reply.content + "".join(str(c.arguments) for c in reply.tool_calls)
    return len(text) // CHARS_PER_TOKEN


def _arguments(raw: str | dict[str, Any]) -> dict[str, Any]:
    if isinstance(raw, dict):
        return raw
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def _pick(task: Task, value: Any, tokens: int, calls: int, reason: str) -> Outcome:
    """The outcome for an answer a model gave: null is an abstention, a non-option is invalid."""
    if value is None:
        return Outcome(None, tokens, calls, reason=reason)
    text = str(value).strip().lower()
    for option in task.options:
        if option.lower() == text:
            return Outcome(option, tokens, calls, reason=reason)
    return Outcome(None, tokens, calls, invalid=True, reason=reason)


def _text_answer(content: str) -> tuple[bool, Any]:
    start, end = content.find("{"), content.rfind("}")
    if start < 0 or end < start:
        return False, None
    try:
        return True, json.loads(content[start : end + 1]).get("answer")
    except (json.JSONDecodeError, AttributeError):
        return False, None


def single_arm(model: Model, views: dict[str, Any]) -> Arm:
    """One call with the question and the views; the reply is `{"answer": option | null}`."""

    def run(task: Task) -> Outcome:
        messages = [
            {"role": "system", "content": SYSTEM + ' Reply with JSON: {"answer": option or null}.'},
            {"role": "user", "content": _user(task, views)},
        ]
        reply = model.complete(messages)
        tokens = _tokens(reply, messages)
        ok, value = _text_answer(reply.content)
        if not ok:
            return Outcome(None, tokens, 1, invalid=True, reason="single")
        return _pick(task, value, tokens, 1, "single")

    return run


def agent_arm(
    model: Model,
    views: dict[str, Any],
    rows: dict[str, Row] | None = None,
    max_turns: int = MAX_TURNS,
) -> Arm:  # fmt: skip
    """A tool loop that ends with the `answer` tool. With ``rows`` the agent may read the
    questionnaire; without them it has only the views. The loop ends at ``max_turns`` with no
    answer."""
    names = ["column_view", *(["read_document"] if rows is not None else []), "answer"]
    tools = [_TOOLS[n] for n in names]
    reason = "agent_docs" if rows is not None else "agent"

    def observe(task: Task, name: str, args: dict[str, Any]) -> str:
        column = str(args.get("column", ""))
        if column not in task.columns:
            return json.dumps({"error": f"ask about one of {task.columns}"})
        if name == "column_view":
            return json.dumps(views.get(column, _bare(column)))
        row = rows.get(column) if rows is not None else None
        if row is None:
            return json.dumps({"error": "the questionnaire does not list this column"})
        return json.dumps({"question": row.question, "item": row.sub, "type": row.type})[
            :MAX_RESULT_CHARS
        ]

    def run(task: Task) -> Outcome:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": _user(task, views)},
        ]
        tokens = calls = 0
        for _ in range(max_turns):
            reply = model.complete(messages, tools)
            tokens += _tokens(reply, messages)
            calls += 1
            if not reply.tool_calls:
                ok, value = _text_answer(reply.content)
                if ok:
                    return _pick(task, value, tokens, calls, reason)
                return Outcome(None, tokens, calls, invalid=True, reason=reason)
            messages.append(
                {
                    "role": "assistant",
                    "content": reply.content or None,
                    "tool_calls": [
                        {
                            "id": c.id,
                            "type": "function",
                            "function": {
                                "name": c.name,
                                "arguments": json.dumps(_arguments(c.arguments)),
                            },
                        }
                        for c in reply.tool_calls
                    ],
                }
            )  # fmt: skip
            for call in reply.tool_calls:
                args = _arguments(call.arguments)
                if call.name == "answer":
                    return _pick(task, args.get("choice"), tokens, calls, reason)
                if call.name not in names:
                    result = json.dumps({"error": f"no tool {call.name}"})
                else:
                    result = observe(task, call.name, args)
                messages.append({"role": "tool", "tool_call_id": call.id, "content": result})
        return Outcome(None, tokens, calls, reason="turns")

    return run


def arms(model: Model | None, rows: dict[str, Row], views: dict[str, Any]) -> dict[str, Arm]:
    """Every arm by name. Without a model only the code arm exists: a missing model ends in a clear
    error for the others, never in a made-up answer."""
    if model is None:
        return {"code": code_answer}
    return {
        "code": code_answer,
        "single": single_arm(model, views),
        "agent": agent_arm(model, views),
        "agent_docs": agent_arm(model, views, rows),
    }
