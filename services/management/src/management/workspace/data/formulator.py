"""Questions in plain words about a data Workspace's table, answered by Data Formulator.

A side branch of the Workspace, outside its phases: the explorer service (``services/explorer``)
runs Data Formulator's agent on a table this adapter hands it, and nothing it answers enters the
study's findings, patterns or handoff.

The adapter reads the table of the Workspace's current data version and follows the seal:

- no outcome declared (a Workspace loaded without one, or before it is declared): every row and
  every column; no look. Unlike the sandbox's code, which waits for the declaration, the explorer
  only reads: with no outcome there is nothing to keep out;
- an outcome before the seal: every row, without the outcome column; no look;
- after the seal (or a Workspace that goes without one): the outcome is read through the gate,
  which gives the exploration rows only and writes a ``Look`` to the study record.

The model is the admin's "explore" profile when saved, else the Platform's stage model
(``explore_config``); its key is never logged nor answered back. ``model`` hands it out for one
project and one member and refuses once the project spent its tokens; whoever calls the model with
it books what the call used with ``book``.
"""

from __future__ import annotations

import base64
import io
import json
import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

import httpx
from logos_dataset.seal import SealGate

from management.configuration.agent_models import explore_config
from management.core.errors import APIError
from management.datasets.personal_columns import Personal
from management.workspace.data import service
from management.workspace.data.store import WorkspaceRecord

logger = logging.getLogger("management.workspace.formulator")

TABLE_NAME = "data"
#: The check a look of the explorer is recorded under.
LOOK_CHECK = "data_formulator"
#: The most result rows an answer shows.
ROWS_SHOWN = 200
#: The longest explanation kept on an answer.
EXPLANATION_CHARS = 600


@dataclass(frozen=True)
class Table:
    parquet: bytes
    rows: int
    columns: list[str]
    #: "all" (every row, no outcome) or "exploration" (the rows the gate gave, with the outcome).
    part: str
    with_outcome: bool
    #: the columns left out since nobody has said whether they hold personal data
    unread: list[str] = field(default_factory=list)
    #: The columns whose personal values are codes (see ``datasets.pseudonyms``).
    personal: tuple[str, ...] = ()
    #: How many rows the whole table has, when only a part of them was read.
    whole: int | None = None


def table(
    record: WorkspaceRecord,
    *,
    allow_unsealed: bool,
    check: str = LOOK_CHECK,
    without: Personal | None = None,
) -> Table:
    """The table the explorer may read now, under the seal's rules (see the module), without the
    columns of personal data; ``without``: nor those nobody has spoken of."""
    work = service.cleaning(record)
    outcome = work.outcome
    hidden = record.personal.hidden if without is None else without.withheld
    if outcome is None or (work.seal is None and not allow_unsealed):
        frame = work.frame.drop(columns=[outcome]) if outcome else work.frame
        frame = frame.drop(columns=[c for c in frame.columns if str(c) in hidden])
        part, with_outcome = "all", False
    else:
        gate = SealGate(work.frame, work.seal, record, allow_unsealed=allow_unsealed)
        frame = gate.exploration(
            check, [c for c in work.frame.columns if str(c) not in hidden or c == outcome]
        )
        frame = frame.drop(columns=[c for c in frame.columns if str(c) in hidden])
        part = "exploration" if gate.seal is not None else "all"
        with_outcome = outcome in frame.columns
    frame = frame.reset_index(drop=True)
    frame.columns = [str(c) for c in frame.columns]
    buffer = io.BytesIO()
    frame.to_parquet(buffer, index=False)
    unread = [] if without is None else sorted(without.unread & set(map(str, work.frame.columns)))
    whole = len(work.frame) if part == "exploration" else None
    return Table(
        buffer.getvalue(), len(frame), list(frame.columns), part, with_outcome, unread, whole=whole
    )


def left_out(unread: Iterable[str]) -> str | None:
    """What an answer says of the columns it could not read, None when it read them all."""
    names = ", ".join(sorted(set(unread)))
    return (
        "Left out until somebody says whether they hold personal data (the dataset's "
        f"personal-columns setting): {names}."
    ) if names else None  # fmt: skip


#: what an answer says when no column of any table may be sent
NOTHING_TO_READ = (
    "No column could be sent: each holds personal data, or nobody has said yet whether it "
    "does. Say it on the dataset's page."
)


def said_of(reads: list[Table]) -> tuple[str | None, bool]:
    """What the answer says of the columns it could not read, and whether it can read none."""
    nothing = not any(r.columns for r in reads)
    note = left_out(c for r in reads for c in r.unread)
    return note or (NOTHING_TO_READ if nothing else None), nothing


@dataclass(frozen=True)
class Model:
    base_url: str
    api_key: str
    model: str
    #: Whose tokens its calls use.
    project_id: UUID
    user_id: UUID | None


async def model(db, app_state, project_id: UUID, user_id: UUID | None) -> Model:
    """The explorer's model (``explore_config``) for this member's work in the project. 503
    FORMULATOR_OFF when none is configured; the budget's own errors when the project spent its
    tokens."""
    from management.workspace.turns import ensure_turn_allowed  # it imports the data kind

    config = await explore_config(db, getattr(app_state, "secret_box", None))
    if config is None:
        raise APIError(503, "FORMULATOR_OFF", "Data Formulator has no model on this server.")
    await ensure_turn_allowed(app_state, db, project_id)
    return Model(config.base_url, config.api_key, config.model, project_id, user_id)


async def book(app_state, model: Model, usage: Any) -> None:
    """Book what a call of the model used, as the explorer reports it (``input_tokens`` and
    ``output_tokens``), in a transaction of its own: the tokens are spent whatever becomes of the
    answer, and an answer is never lost because they could not be booked."""
    if not isinstance(usage, dict):
        return
    try:
        async with app_state.session_factory() as db:
            await app_state.workspace_spending.record_explore(
                db,
                model.project_id,
                model.user_id,
                model=model.model,
                input_tokens=int(usage.get("input_tokens") or 0),
                output_tokens=int(usage.get("output_tokens") or 0),
            )
            await db.commit()
    except Exception:  # noqa: BLE001 - see above; the log says what is missing from the ledger
        logger.exception("the tokens of an Explore call were not booked: %s", usage)


async def _explore_stream(client, url, request, on_code, model):
    """/explore as NDJSON: each piece of the model's output goes to ``on_code`` as it arrives;
    returns the response and the answer (None when the explorer did not stream one)."""
    async with client.stream("POST", url, json=request) as response:
        if response.status_code != 200 or "ndjson" not in response.headers.get("content-type", ""):
            await response.aread()
            return response, None
        answer = None
        async for line in response.aiter_lines():
            if not line.strip():
                continue
            event = json.loads(line)
            if event.get("event") == "code":
                text = event.get("text")
                on_code(
                    None if event.get("reset") else str(text or "").replace(model.api_key, "[key]")
                )
            elif event.get("event") == "result" and isinstance(event.get("data"), dict):
                answer = event["data"]
        if answer is None:
            answer = {"status": "error", "message": "Data Formulator stopped before it answered."}
        return response, answer


async def explain(
    app_state,
    model: Model,
    question: str,
    refined_goal: Any,
    rows: list[dict[str, Any]],
    on_text: Callable[[str], None],
) -> str | None:
    """The explorer's plain-language explanation of ``rows``, each piece handed to ``on_text``
    as the model writes it; None when it could not be written (the answer stands without it)."""
    request = {
        "question": question,
        "refined_goal": refined_goal if isinstance(refined_goal, dict) else {},
        "rows": rows,
        "gateway_base": model.base_url,
        "lease": model.api_key,
        "model": model.model,
    }
    pieces: list[str] = []
    usage = None
    try:
        async with (
            httpx.AsyncClient(
                timeout=app_state.settings.explorer_timeout_seconds,
                transport=getattr(app_state, "explorer_transport", None),
            ) as client,
            client.stream(
                "POST",
                f"{app_state.settings.explorer_url.rstrip('/')}/explain-result",
                json=request,
            ) as response,
        ):
            if response.status_code != 200:
                return None
            failed = False
            async for line in response.aiter_lines():
                if line.startswith("event: error"):
                    failed = True
                elif line.startswith("data:"):
                    event = json.loads(line[5:])
                    usage = event.get("usage") or usage
                    piece = event.get("text")
                    if isinstance(piece, str) and piece and not failed:
                        piece = piece.replace(model.api_key, "[key]")
                        pieces.append(piece)
                        on_text(piece)
            if failed:
                return None
    except (httpx.HTTPError, ValueError) as exc:
        logger.warning("explanation stream failed: %s", type(exc).__name__)
        return None
    finally:
        await book(app_state, model, usage)
    return "".join(pieces) or None


#: The rows of a parent's answer Data Formulator is shown as a sample in a follow-up.
SAMPLE_ROWS = 10


HIDDEN_MESSAGE = "This answer is the table itself; ask for a summary, a grouping or a chart."


def passes_through(read: Table, row_count: Any, columns: list[Any]) -> bool:
    """Whether an answer is the table read, shown again: as many rows as were read and no column
    that is not one of the table's (a copy, a reorder, a subset of columns, a sort). A filter, a
    top N, a grouping or a new column is not. Such an answer's rows are never returned: raw rows
    do not leave the Workspace."""
    if not isinstance(row_count, int) or row_count <= 0 or row_count != read.rows:
        return False
    return bool(columns) and all(str(c) in read.columns for c in columns)


def tidy(text: str, limit: int) -> str:
    """The text with each line's spaces collapsed and blank lines dropped, cut to ``limit``
    characters at a line (bullet) boundary; a first line longer than that is cut as it is."""
    lines = [" ".join(line.split()) for line in text.splitlines()]
    kept: list[str] = []
    for line in (x for x in lines if x):
        if len("\n".join([*kept, line])) > limit:
            break
        kept.append(line)
    return "\n".join(kept) if kept else (lines and next((x for x in lines if x), ""))[:limit]


def scoped(question: str, reads: list[tuple[str, Table]]) -> str:
    """The question, with what an answer must know about the rows it did not read: without it a
    count of the rows read is told as the size of the whole dataset."""
    parts = [
        f"{read.rows} of the {read.whole} rows of {name}"
        for name, read in reads
        if read.whole is not None and read.rows < read.whole
    ]
    if not parts:
        return question
    return (
        f"{question}\n\nOnly a part of the data is read here: {', '.join(parts)}. The other rows "
        "are kept aside to test hypotheses later. Every count, total and average is of the rows "
        "read: when the answer gives one, say in its first sentence that it is among those rows, "
        "with both numbers, and never call them the whole dataset or the whole study."
    )


async def ask(
    app_state,
    model: Model,
    read: Table,
    question: str,
    parent: tuple[list[dict[str, Any]], list[dict[str, Any]]] | None = None,
    *,
    extra_tables: list[tuple[str, Table]] | None = None,
    name: str = TABLE_NAME,
    on_text: Callable[[str], None] | None = None,
    on_code: Callable[[str | None], None] | None = None,
) -> dict[str, Any]:
    """The explorer's answer to ``question`` over ``read``: status, code, rows, chart and the
    agent's ``dialog`` (to be kept server-side, never returned). A failed or timed-out call is an
    answer with status "error", not an exception. ``parent`` is a follow-up: the parent answer's
    dialog and its result rows (the explorer re-runs the parent's script over ``read``).
    With ``on_text`` the result's explanation is asked for afterwards and handed to it piece by
    piece as the model writes it (Explore's ask stream); with ``on_code`` the analysis model's
    output (its plan and code) is too, None marking a new attempt."""
    reads = [(name, read), *(extra_tables or [])]
    note, nothing = said_of([item for _, item in reads])
    reads = [(label, item) for label, item in reads if item.columns]
    if nothing:
        return {
            "status": "error", "message": note[:300], "part": read.part, "rows_read": read.rows,
            "with_outcome": False, "label": None,
        }  # fmt: skip
    settings = app_state.settings
    engine_question = scoped(question, [(name, read), *(extra_tables or [])])
    request = {
        "table": base64.b64encode(reads[0][1].parquet).decode(),
        "table_name": reads[0][0],
        "question": engine_question,
        "gateway_base": model.base_url,
        "lease": model.api_key,
        "model": model.model,
    }
    if on_text is not None:
        request["explain"] = False
    if on_code is not None:
        request["stream"] = True
    if len(reads) > 1:
        request.pop("table")
        request.pop("table_name")
        request["tables"] = [
            {"name": label, "table": base64.b64encode(item.parquet).decode()}
            for label, item in reads
        ]
    if parent is not None:
        request["dialog"] = parent[0]
        request["data_sample"] = list(parent[1])[:SAMPLE_ROWS]
    answer: dict[str, Any] | None = None
    message = "Data Formulator could not be reached."
    try:
        async with httpx.AsyncClient(
            timeout=settings.explorer_timeout_seconds,
            transport=getattr(app_state, "explorer_transport", None),
        ) as client:
            url = f"{settings.explorer_url.rstrip('/')}/explore"
            if on_code is None:
                response = await client.post(url, json=request)
            else:
                response, streamed = await _explore_stream(client, url, request, on_code, model)
                if streamed is not None:
                    answer = streamed
        if answer is None:
            if response.status_code == 409:
                body = response.json()
                if body.get("code") == "EXPLORER_BUSY":
                    raise APIError(
                        409, "EXPLORER_BUSY", "Data Formulator is busy; try again later."
                    )
            body = response.json() if response.is_success else None
            if isinstance(body, dict):
                answer = body
            else:
                message = f"Data Formulator answered with status {response.status_code}."
    except httpx.TimeoutException:
        message = "Data Formulator timed out."
    except (httpx.HTTPError, ValueError) as exc:
        logger.warning("explorer call failed: %s", type(exc).__name__)
    await book(app_state, model, (answer or {}).get("usage"))
    shown = {
        "part": read.part,
        "rows_read": read.rows,
        "with_outcome": read.with_outcome,
        "label": "exploratory" if read.with_outcome else None,
    }
    if answer is None or answer.get("status") != "ok":
        if (answer or {}).get("code") == "EXPLORER_BUSY":
            raise APIError(409, "EXPLORER_BUSY", "Data Formulator is busy; try again later.")
        said = str((answer or {}).get("message") or message)
        return {"status": "error", "message": said.replace(model.api_key, "[key]")[:300], **shown}
    rows = list(answer.get("rows") or [])[:ROWS_SHOWN]
    columns = answer.get("columns") or (list(rows[0]) if rows else [])
    if not rows and not columns and not answer.get("row_count"):
        names = ", ".join(read.columns)
        message = (
            "No table came back for this question. Ask for one thing at a time, and name the "
            "columns to use: "
        )
        return {
            "status": "error",
            "message": f"{message}{names}."[:300],
            **shown,
        }
    hidden = any(passes_through(item, answer.get("row_count"), columns) for _, item in reads)
    explanation = None
    if hidden:
        rows = []
    else:
        # the explorer reads the result rows aloud: never for rows that are held back
        text = answer.get("explanation")
        if on_text is not None and rows:
            text = await explain(
                app_state, model, engine_question, answer.get("refined_goal"), rows, on_text
            )
        if isinstance(text, str):
            explanation = tidy(text, EXPLANATION_CHARS) or None
    return {
        "status": "ok",
        "question": question,
        "code": answer.get("code"),
        "rows": rows,
        "row_count": answer.get("row_count"),
        "columns": columns,
        "chart": answer.get("chart"),
        "refined_goal": answer.get("refined_goal"),
        "explanation": explanation,
        "df_version": answer.get("df_version"),
        "dialog": answer.get("dialog") or None,
        "rows_hidden": hidden,
        "message": " ".join(m for m in (HIDDEN_MESSAGE if hidden else None, note) if m) or None,
        **shown,
    }
