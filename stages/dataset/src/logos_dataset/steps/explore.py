"""``explore``: a Data Formulator analyst explores the exploration rows and reports what it found.

Only the exploration rows of the split in the data card, and only variables that are not
identifiers, free text or possible PII, are written to the analyst's workspace; system- and
user-missing cells are null. The confirmation rows never leave this process's memory. The report
keeps every executed code block, the analyst's summary text (apart, as model text) and the name and
shape of every derived table; no output text and no table row is kept. Findings are exploratory,
never evidence.

Experimental and off by default: Data Formulator shows sample rows to its model, and its local
sandbox (an audit hook) is not a security boundary.

Data Formulator is optional (extra ``df``). When it is missing, or ``explore`` is off, or the card
has no split, or anything in the set-up fails, the step writes an empty report with a gap and the
run goes on.
"""

from __future__ import annotations

import os
import secrets
import tempfile
from collections.abc import Iterable
from io import BytesIO
from pathlib import Path
from typing import Any

import pandas as pd
from logos_contract.artifacts import AccessRecord, DataCard, Variable
from logos_engine import BudgetExhausted, RunContext, StageCapReached, StepResult
from logos_tables.masks import settled_mask, valid_mask
from logos_tables.split import exploration_mask

from logos_dataset.case import objective_of, read_case
from logos_dataset.df_client import BudgetedClient, StageChatClient
from logos_dataset.jsonsafe import to_jsonable
from logos_dataset.profiling import is_merged
from logos_dataset.reading import Loaded
from logos_dataset.steps.describe import CARD
from logos_dataset.steps.ingest import INGEST, TABLE

STEP = "explore"
EXPLORE = "explore.json"
EXPLORE_MD = "explore.md"
TABLE_NAME = "survey"  # the table's name for the analyst
MAX_PROPOSE_CHARS = 8000
_GROUP_LEVELS = (2, 8)
_MAX_NAMED = 4


# -- what the analyst sees -----------------------------------------------------------------


def allowed_variables(card: DataCard) -> list[Variable]:
    """Not an identifier, not free text, not possible PII."""
    return [
        v
        for v in card.variables
        if v.kind not in ("identifier", "free_text") and "possible_pii" not in v.flags
    ]


def exploration_table(
    frame: pd.DataFrame, card: DataCard, loaded: Loaded, settings: Any
) -> pd.DataFrame:
    """The exploration rows of the allowed variables, with the card's decisions applied (as in
    ``propose``): a blank the card says means a value takes it; a missing or user-missing cell,
    and a level the researcher made missing, is null."""
    assert card.split is not None
    rows = exploration_mask(card.n_rows, card.split)
    index = {v.name: i for i, v in enumerate(card.variables)}
    columns: dict[str, pd.Series] = {}
    for v in allowed_variables(card):
        column = frame.iloc[:, index[v.name]]
        valid = valid_mask(column, v.name, loaded, settings)
        settled = settled_mask(column, v, valid)
        if v.blank_means is not None:
            column = column.mask(settled & ~valid, v.blank_means)
        column = column.where(settled)
        columns[v.name] = (pd.to_numeric(column) if v.type == "numeric" else column)[rows]
    return pd.DataFrame(columns).reset_index(drop=True)


def _levels(v: Variable) -> int:
    """The listed levels; the merged entry of rare levels is not a level."""
    return len([x for x in v.values if not x.missing and not is_merged(x.value)])


def fixed_questions(card: DataCard, objective: str | None) -> list[str]:
    """The questions put to the analyst: text built by code, never by a model."""
    allowed = allowed_variables(card)
    first = (
        f"Explore how this objective shows in the data: {objective}. "
        "Which variables relate to it, and how strongly?"
        if objective
        else "Which variables in this dataset vary together most strongly?"
    )
    targets = [v for v in allowed if v.role in ("target", "both")]
    if not targets:
        scored = [v for v in allowed if v.measure in ("ordinal", "scale")]
        targets = sorted(scored, key=lambda v: v.summary.n_missing)
    groups = [
        v
        for v in allowed
        if v.measure == "nominal"
        and v.kind == "single"
        and _GROUP_LEVELS[0] <= _levels(v) <= _GROUP_LEVELS[1]
    ]
    second = (
        "How do the main outcome-like variables (role target in the card, else ordinal/scale "
        "variables with few missing values) differ across the main groups (nominal variables "
        "with 2-8 levels)?"
    )
    if targets and groups:
        outcomes = ", ".join(v.name for v in targets[:_MAX_NAMED])
        by = ", ".join(v.name for v in groups[:_MAX_NAMED])
        second += f" Outcome-like variables: {outcomes}. Groups: {by}."
    third = (
        "Which variables have unusual distributions, ceiling or floor effects, or many missing "
        "values that would limit an analysis?"
    )
    return [first, second, third]


# -- what is kept --------------------------------------------------------------------------


def _dig(value: Any, *path: str) -> Any:
    for key in path:
        if not isinstance(value, dict):
            return None
        value = value.get(key)
    return value


def _table(event: dict[str, Any]) -> dict[str, Any] | None:
    """The name and shape of a derived table. Its rows are not kept."""
    result = _dig(event, "content", "result")
    rows = _dig(result, "content", "rows")
    if not isinstance(result, dict) or not isinstance(rows, list):
        return None
    rows = [r for r in rows if isinstance(r, dict)]
    total = _dig(result, "content", "virtual", "row_count")
    return {
        "title": str(_dig(event, "content", "question") or ""),
        "n_rows": total if isinstance(total, int) else len(rows),
        "n_columns": len(dict.fromkeys(k for r in rows for k in r)),
    }


def collect(events: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """The executed code, the derived tables (name and shape), the summary and the errors."""
    record: dict[str, Any] = {"summary": "", "code_blocks": [], "tables": [], "errors": []}
    for event in events:
        kind = event.get("type")
        if kind == "tool_start" and event.get("tool") == "execute_python_script":
            record["code_blocks"].append(
                {"purpose": event.get("purpose"), "code": event.get("code")}
            )
        elif kind == "tool_result" and event.get("tool") == "execute_python_script":
            if record["code_blocks"]:
                block = record["code_blocks"][-1]
                block["status"] = event.get("status")
                block["error"] = event.get("error")
        elif kind == "result" and (table := _table(event)):
            record["tables"].append(table)
        elif kind == "completion":
            record["summary"] = str(_dig(event, "content", "summary") or "")
        elif kind == "error":
            record["errors"].append(str(event.get("message") or "error"))
    return record


# -- Data Formulator -----------------------------------------------------------------------


def load_df() -> tuple[Any, Any]:
    """``(AnalystAgent, Workspace)``. Raises when Data Formulator is not installed.

    The environment is set before the import: no model-cost fetch from the network, no writes
    to the user's home, a code-signing secret per process."""
    os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    if "DATA_FORMULATOR_HOME" not in os.environ:  # one folder per process, made only when needed
        os.environ["DATA_FORMULATOR_HOME"] = tempfile.mkdtemp(prefix="logos-df-home-")
    os.environ.setdefault("DF_CODE_SIGNING_SECRET", secrets.token_hex(32))
    from data_formulator.analyst.agent import AnalystAgent
    from data_formulator.datalake.workspace import Workspace

    return AnalystAgent, Workspace


def _explore_question(ctx: RunContext, agent: Any, question: str) -> dict[str, Any]:
    events: list[dict[str, Any]] = []
    failure: str | None = None
    stream = agent.run([{"name": TABLE_NAME}], question)
    while True:
        try:
            event = next(stream)
        except StopIteration:
            break
        except (BudgetExhausted, StageCapReached):
            raise  # the run or stage budget is used up: the runner pauses or ends the stage
        except Exception as exc:  # a failed analyst run is a recorded error, not a failed step
            failure = f"{type(exc).__name__}: {exc}"
            break
        ctx.checkpoint()  # outside the try: a pause or cancel must stop the step
        events.append(event)
    record = collect(events)
    if failure:
        record["errors"].append(failure)
    return {"question": question, **record}


def _skipped(reason: str) -> dict[str, Any]:
    gap = f"explore: skipped ({reason})"
    return {"status": "skipped", "access": [], "gaps": [gap], "questions": []}


def explore(ctx: RunContext, card: DataCard, frame: pd.DataFrame, loaded: Loaded) -> dict[str, Any]:
    settings = ctx.settings
    if not settings.explore:
        return _skipped("explore is off")
    if card.split is None:
        return _skipped("the data card has no split")
    variables = allowed_variables(card)
    if not variables:
        return _skipped("no variable may be shown")
    try:
        agent_class, workspace_class = load_df()
    except Exception as exc:  # not installed, or its import failed
        return _skipped(f"data formulator is not available: {type(exc).__name__}: {exc}")
    questions = fixed_questions(card, objective_of(read_case(ctx)))[: settings.explore_questions]
    records = []
    with tempfile.TemporaryDirectory(
        prefix="logos-df-ws-", ignore_cleanup_errors=True
    ) as directory:
        try:  # nothing in the set-up may fail the run
            table = exploration_table(frame, card, loaded, settings)
            llm = ctx.llm("stage")
            model = getattr(getattr(llm, "cfg", None), "model", None) or "stage"
            budgeted = BudgetedClient(llm, ctx.budget.child("explore", settings.explore_max_tokens))
            client = StageChatClient(budgeted, str(model))
            workspace = workspace_class("logos-explore", workspace_path=Path(directory))
            workspace.write_parquet(table, TABLE_NAME)
            agents = [
                agent_class(
                    client=client,
                    workspace=workspace,
                    max_iterations=settings.explore_max_iterations,
                )
                for _ in questions
            ]
        except Exception as exc:
            return _skipped(f"{type(exc).__name__}: {exc}")
        for question, agent in zip(questions, agents, strict=True):
            records.append(_explore_question(ctx, agent, question))
            if budgeted.stop is not None:  # DF hid it in an error event: the run pauses or ends
                raise budgeted.stop
            if budgeted.spent:
                break
    skipped = len(questions) - len(records)
    gaps = []
    if skipped:
        gaps.append(
            f"explore: token allowance used up; {skipped} of {len(questions)} "
            "questions not explored"
        )
    access = AccessRecord(
        actor="data_formulator",
        what=f"exploratory analysis of {len(variables)} variables",
        rows="exploration",
        detail=f"{len(table)} rows",
    )
    return {
        "status": "ran",
        "access": [access.model_dump(mode="json")],
        "gaps": gaps,
        "variables": [v.name for v in variables],
        "n_rows": len(table),
        "n_errors": sum(len(r["errors"]) for r in records),
        "questions": records,
    }


# -- text ----------------------------------------------------------------------------------


def render_markdown(report: dict[str, Any]) -> str:
    lines = ["# Exploration (exploratory, on the exploration rows only; not evidence)", ""]
    if report["status"] != "ran":
        return "\n".join([*lines, *(f"- {g}" for g in report["gaps"])]) + "\n"
    lines += [
        f"Data Formulator explored {report['n_rows']} exploration rows of "
        f"{len(report['variables'])} variables. Errors: {report['n_errors']}.",
        "Output text and table rows are not kept: only the code, the notes and the table shapes.",
        *(f"- {g}" for g in report["gaps"]),
        "",
    ]
    for number, item in enumerate(report["questions"], 1):
        lines += [f"## Question {number}", "", item["question"], ""]
        lines += ["### Analyst notes (model text)", "", item["summary"] or "(none)", ""]
        lines += ["### Executed code", ""]
        for block in item["code_blocks"]:
            lines += [f"Purpose: {block.get('purpose') or ''}", "", "```python"]
            lines += [block["code"] or "", "```", ""]
            if block.get("error"):
                lines += [f"Error: {block['error']}", ""]
        for table in item["tables"]:
            shape = f"{table['n_rows']} rows x {table['n_columns']} columns"
            lines += [f"Table: {table['title']} ({shape})", ""]
        lines += [f"Error: {e}" for e in item["errors"]]
    return "\n".join(lines) + "\n"


def propose_text(report: dict[str, Any]) -> str:
    """The analyst's summaries for the ``propose`` prompt, at most ``MAX_PROPOSE_CHARS``."""
    if report.get("status") != "ran":
        return "none"
    parts = []
    for item in report["questions"]:
        parts.append(f"Q: {item['question']}")
        if item["summary"]:
            parts.append(f"Notes (model text): {item['summary']}")
    text = "\n".join(parts) or "none"
    return text if len(text) <= MAX_PROPOSE_CHARS else text[:MAX_PROPOSE_CHARS] + "\n[truncated]"


def run(ctx: RunContext) -> StepResult:
    card = DataCard.model_validate(ctx.read_json("describe", CARD))
    frame = pd.read_parquet(BytesIO(ctx.read_bytes("ingest", TABLE)))
    loaded = Loaded.from_report(frame, ctx.read_json("ingest", INGEST))
    report = to_jsonable(explore(ctx, card, frame, loaded))
    return StepResult(outputs={EXPLORE: report, EXPLORE_MD: render_markdown(report)})
