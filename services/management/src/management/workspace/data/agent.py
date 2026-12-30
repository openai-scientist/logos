"""The data agent's tools beside those of ``tools``: reading the table and its documents, writing
down what the columns and the data mean, the question to the researcher, and taking in a public
dataset.

- What the agent writes down cites the record, a document or the researcher's own words (``cite``);
  code checks that each exists and that a quote is where it says. What nothing confirms is kept as
  the agent's assumption, with its limitation.
- The agent settles columns, roles, times and the context itself; the researcher corrects any of
  it by a route, and the record keeps who settled apart from who corrected.
- A chart the agent writes (a Vega-Lite spec, made with Altair in the sandbox) rests on one run: it
  keeps the honesty rules and the pinned schema, and draws only the run's numbers.
- The metadata of a public dataset come from the catalogues' APIs; the download runs in management
  through ``fetch`` and the Platform's intake.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import inspect
import io
import json
import logging
from collections.abc import Mapping, Sequence
from pathlib import PurePosixPath
from typing import Annotated, Any, Literal
from urllib.parse import urlsplit
from uuid import UUID, uuid4

from fastapi.concurrency import run_in_threadpool
from logos_agent import Option, Refused, Result, Role, ToolSpec, tool
from logos_agent.disclosure import FURTHEST
from logos_agent.questions import EASY, Context, Pick, Picture
from logos_data.objects import NO_REASON, Document, PhaseSummary
from logos_data.params import SETTABLE, Params
from logos_data.statements import Moment
from logos_dataset.cleaning import CleaningError
from logos_dataset.context import OUT_OF_RANGE, UNDERSTANDING
from logos_dataset.coverage import CATALOGUE
from logos_dataset.dictionary import (
    ROLES,
    add_document,
    confirm_role,
    extract_text,
    meanings,
    propose_meaning,
    roles_of,
)
from logos_dataset.explain import SENTENCES
from logos_dataset.phases import PLAN
from logos_dataset.rebuild import readable_from_bytes
from pydantic import BaseModel, Field
from sqlalchemy import select

from management.access.service import require_project_access
from management.core.errors import APIError
from management.core.sessions import Principal
from management.datasets import personal_columns
from management.datasets.dataset_ingest import create_dataset_with_version, upload_target
from management.datasets.intake import raw_bytes
from management.datasets.models import Dataset
from management.datasets.models import DatasetVersion as PlatformVersion
from management.datasets.service import receive_csv
from management.identity.models import User
from management.workspace import answer_check, objects, report, runs
from management.workspace import ask as ask_flow
from management.workspace.ask import CLAIM_LOWERED, Asked, AskPlan, answered, waits
from management.workspace.data import critic, fetch, service
from management.workspace.data.brief import brief
from management.workspace.data.cite import (
    ANSWER,
    MESSAGE,
    Citations,
    Evidence,
    RestsOn,
    card,
    open_result,
    vouched,
)
from management.workspace.data.critic import ANSWER_CHECK
from management.workspace.data.jobs import KNOWN, jobs_of
from management.workspace.data.lifecycle import (
    corrected_by_the_researcher,
    latest_revision,
    published_from_recipe,
    published_of_revision,
)
from management.workspace.data.lifecycle_routes import (
    changed_since_agreed,
    publish_revision_as,
    refused_now,
)
from management.workspace.data.reading import gathered
from management.workspace.data.sandbox import STARTS_AGAIN
from management.workspace.data.store import data_id
from management.workspace.data.tables import TABLE_NAME, cached_parent
from management.workspace.data.tools import READ_AGAIN, range_source
from management.workspace.exposure import (
    OPEN,
    STRICT,
    may_see,
    personal_now,
    versions_now,
)
from management.workspace.models import StudyRecord, Workspace
from management.workspace.phases import PhaseAccess, once_a_phase
from management.workspace.record import (
    Actor,
    core_id,
    study_reads,
    study_writes,
)
from management.workspace.statements import NAME_IT, RECORD, said_in, state, their_words
from management.workspace.turns import STUDY_RECORD

ASK_DESCRIPTION = """Ask the researcher what only they can say.
``kind``: ``method`` (how to do something: you choose, give it as the recommended option; it does
not wait, and they may change it later), ``fact`` (only the data's source knows it) or ``value`` (a
goal or a preference of theirs). ``scope``: the columns it is about. ``blocks``: the tools that
must wait if they leave it for later. ``settles``: the old words of a question they put off, when
you ask it again. ``follows_check``: the id of a check that found their answer at odds with the
documents or the data; ask about that difference alone.

Ask only what changes the result and what neither the documents nor the data settle, never again
what they answered. Speak of what they know (how the file was made, when a value was written down);
the technical class of a thing (a role, a leak) is yours to settle.
Right: "I take one row to be one visit, because the same patient comes back on later dates. Is
that right?" / "I take duration to be written after the call ended, because it holds how long the
call lasted. Is that right?"
Wrong: "What is one row?" / "Is this a leakage feature?" / "exploration rows" / "revision 7".
A measurement that shows a defect (rows equal on every column, values exactly 1000 times the rest)
supports the repair: recommend it, not "unclear, keep as it is"."""
#: A named kind of the library for a finding of the agent, read from its own templates: one thing
#: has one name in the record.
KIND = (
    "The library's word where it has one: "
    + ", ".join(k for k in SENTENCES if k not in ("clear", "skipped"))
    + "; else a short snake_case name."
)
DOCUMENT_SOURCE = "catalogue"
#: The first lines of each other sheet ``data_documents`` gives: enough to tell notes from a table.
SHEET_DOCUMENT_LINES = 60

logger = logging.getLogger(__name__)


# ---- what the tools take -----------------------------------------------------------------------


class CodeMeaning(BaseModel):
    value: Annotated[str, Field(description="As the table writes it, such as -1.")]
    means: str


class ColumnItem(BaseModel):
    """What one column, or several alike, mean. Give what you know; the rest stays as it was."""

    columns: list[str]
    meaning: str = ""
    role: Annotated[
        Literal[tuple(r for r in ROLES if r != "outcome")] | None,  # type: ignore[valid-type]
        Field(
            description="unit names the case a row belongs to, identifier the row itself; time is "
            "when the row was observed; weight, stratum and cluster are a survey's design; measure "
            "is measured on the unit. The outcome goes to data_declare_outcome."
        ),
    ] = None
    unit: str = ""
    day_first: Annotated[
        bool | None, Field(description="Of a date in figures: whether the day comes first.")
    ] = None
    measured: Annotated[
        Moment | Literal["not_known"] | None,
        Field(
            description="When it was measured. before_groups: before anyone was given or chose the "
            "group compared. after_groups: after that, before the outcome. before_outcome: before "
            "the outcome, and nothing says more. after_outcome makes it a forbidden predictor, so "
            "it needs a sign (its meaning, a document). not_known: they cannot say; an answer like "
            "'I cannot tell' is this, with its record."
        ),
    ] = None
    codes: Annotated[
        list[CodeMeaning], Field(description="Special values the cited document explains.")
    ] = []
    evidence: Annotated[
        list[Evidence],
        Field(
            description="What you read it in. When it was measured is kept as theirs only with "
            f"{NAME_IT}. For what somebody gave or set (a treatment, a version), the first quote "
            "is the passage on how it was given, by a draw or by choice: a later stage reads "
            "whether a cause can be told from that quote alone."
        ),
    ] = []
    rests_on: Annotated[
        RestsOn,
        Field(
            description="Who says the meaning, day_first and measured: a document or their own "
            "words, quoted; or nobody (you infer it, or they did not know): kept as your "
            "assumption."
        ),
    ] = "assumed"
    reason: str = ""


class SizeSaid(BaseModel):
    """The smallest difference that would change their decision."""

    outcome: Annotated[str, Field(description="The outcome column it is a difference in.")]
    amount: Annotated[float, Field(gt=0)]
    unit: Annotated[str, Field(description="Its unit in their words, such as minutes per visit.")]
    as_recorded: Annotated[
        bool,
        Field(
            description="True when the amount is a difference in the very unit the outcome's "
            "column is recorded in; false when it would first be converted, or is a percentage."
        ),
    ]
    evidence: Annotated[
        list[Evidence], Field(description=f"The passage of a document, or {NAME_IT}.")
    ] = []
    reason: str = ""


class Topic(BaseModel):
    topic: Literal[UNDERSTANDING]  # type: ignore[valid-type]
    conclusion: str
    evidence: list[Evidence]
    confidence: Literal["high", "medium", "low"]
    unknowns: Annotated[list[str], Field(description="What stays open, below high.")] = []
    implication: Annotated[str, Field(description="What it means for the analysis.")]


#: the parts of a context that rest on each part that cites
RESTS_ON = {
    "evidence": ("domain", "certainty", "alternatives", "datasheet", "compares"),
    "history_evidence": ("history", "prior_processing"),
}


class Alternative(BaseModel):
    reading: str
    why_not: str


class Unknown(BaseModel):
    what: str
    implication: str


class Operation(BaseModel):
    operation: str
    evidence: list[Evidence]


class Datasheet(BaseModel):
    creator: str | None = None
    purpose: str | None = None
    funding: str | None = None
    unit_of_observation: str | None = None
    sampling: str | None = None
    collection: str | None = None
    time_and_place: str | None = None
    intended_uses: str | None = None


class RowsSaid(BaseModel):
    """What the rows are, when no column names their unit."""

    one_row: Annotated[
        Literal["one_case", "unknown"] | None,
        Field(description="unknown: nobody can say whether rows repeat a case; a limitation."),
    ] = None
    in_time_order: bool = False
    evidence: list[Evidence]
    reason: str


class Score(BaseModel):
    """How a class outcome is scored, from the shares of its classes and the purpose."""

    metric: str
    baseline: str
    reason: str


class Number(BaseModel):
    name: str
    value: float


class FindingItem(BaseModel):
    """What your code found that no finding of the library reports. With ``low`` or ``high``: a
    valid range of the columns, and code counts what lies outside; look at both ends. One nobody
    settles goes to Design whole, as a doubt its plan tries: far values you cannot explain in a
    column the answer rests on are one. Give the range their like rows sit in, and code measures
    what they are beside those rows: the same number of times off everywhere is another unit.
    A look that found nothing wrong is no finding."""

    name: str
    kind: Annotated[str, Field(description=KIND)] = OUT_OF_RANGE
    columns: list[str]
    evidence: Annotated[
        list[str], Field(description="Ids of runs of yours, or of findings of the library.")
    ] = []
    reason: str
    numbers: Annotated[list[Number], Field(description="Those the run printed.")] = []
    low: float | None = None
    high: float | None = None
    source: Annotated[
        Evidence | None, Field(description="What says the range; none: your reason does.")
    ] = None
    covers: Annotated[
        Literal[tuple(CATALOGUE)] | None,  # type: ignore[valid-type]
        Field(description="The unchecked kind of error this looked for, whatever it found."),
    ] = None


class ClassifyItem(BaseModel):
    """What one finding is, or several that one reason decides alike."""

    finding_ids: list[str]
    status: Annotated[
        Literal["error", "signal", "unknown", "false_alarm", "kept"],
        Field(
            description="error: wrong, or in a form an analysis would misread, so a step answers "
            "it. signal: real and usable as it is, rare or far values with no sign of an error "
            "included. unknown: signs of both and no measurement favours one; it goes into the "
            "multiverse. Where one is favoured and nobody can confirm it, that is no unknown: "
            "propose the change it asks for, with the other reading in its reason, and they decide "
            "with both before them. false_alarm: the check is mistaken here, as a run shows. "
            "kept: a defect left as it is, which becomes a limitation."
        ),
    ]
    reason: str
    evidence: Annotated[
        list[Evidence],
        Field(
            description="What you looked at; none: the finding alone, which backs no false_alarm."
        ),
    ] = []


async def _sheet_documents(store, original, sheet: str) -> list[dict[str, Any]]:
    """The text of every sheet of a workbook but ``sheet``, its first lines and how many it has;
    none for any other file or an original that cannot be read."""
    if not sheet or original is None or original.storage_key is None:
        return []
    try:
        data = await raw_bytes(store, original.storage_key)
        read = await run_in_threadpool(
            readable_from_bytes, data, PurePosixPath(original.storage_key).name, None, sheet
        )
    except Exception as error:  # the message may quote a cell: only its kind is logged
        logger.info("sheets not read as documents: %s", type(error).__name__)
        return []
    documents = []
    for name, text in read.documents:
        lines = text.splitlines()
        shown = "\n".join(lines[:SHEET_DOCUMENT_LINES])
        documents.append({"sheet": name, "lines": len(lines), "text": shown})
    return documents


#: The question flow of a data Workspace (``ask``): where its agent looks, who checks an answer.
DATA_ASK = AskPlan(check=ANSWER_CHECK)


def asks_for(app_state, workspace_id: UUID):
    """The check of a question in a data Workspace (``ask.asks_for``)."""
    return ask_flow.asks_for(app_state, workspace_id, DATA_ASK)


def _phase_summaries(record) -> list[dict[str, Any]]:
    return [
        {"phase": s.phase, "text": s.text, "open": list(s.open), "carried": list(s.carried)}
        for s in record.items(PhaseSummary)
        if s.plan == "data"  # type: ignore[attr-defined]
    ]


def agent_toolkit(context) -> list[ToolSpec]:
    actor = Actor("agent", context.user_id, f"{context.role}:{context.model}")
    by = f"agent:{context.role}"
    reviewer = str(context.user_id)  # a decision runs once this person said yes

    floor = 0

    async def run(work) -> Any:
        def scoped(record):
            nonlocal floor
            floor = record.floor
            return work(record)

        try:
            return await jobs_of(context.app_state).run(
                context.app_state, context.workspace_id, scoped, actor
            )
        except KNOWN as error:
            raise Refused(str(error)) from error

    cites = Citations(context, run)

    def ref(kind: str, core: str) -> dict[str, Any]:
        return objects.ref(f"data.{kind}", data_id(core, context.workspace_id, floor), 1)

    note = ask_flow.noter(context)

    # ---- reading the data -----------------------------------------------------------------------

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["columns"],
        title="Read the columns of the data",
    )
    async def data_columns(
        levels: int = 20, rows: int = 5, only: list[str] | None = None
    ) -> Result:
        """Every column: its type, role, distinct and missing counts, meaning, most common values
        and, for numbers, quantiles, zeros and how far the smallest and largest lie from the rest;
        then a few rows; ``only``: of the columns named. No check flags a value for being far away,
        so a unit, a code or a 0 that is no amount shows here, and a text column says how many of
        its cells are numbers. The outcome shows its name, its meaning and any words among its
        numbers, such as "?". Where you may not see the values, each column says how far its
        furthest one lies (``middle_halves_from_median``: from the median, in widths of the middle
        half): a large one asks for a look at the unit or a code."""
        if context.scope != OPEN:
            made = await run(lambda r: service.columns_view(r, 0, 0, only))
            counts = {
                c["name"]: {
                    "n": made["n_rows"],
                    **{k: c[k] for k in ("missing", "distinct") if c.get(k) is not None},
                    **({FURTHEST: far} if (far := service.furthest(c)) is not None else {}),
                }
                for c in made["columns"]
            }
            return Result({"columns": counts}, words=list(counts))
        made = await run(lambda r: service.columns_view(r, max(0, levels), max(0, rows), only))
        return Result(made, rows=len(made["sample"]))

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        name=STUDY_RECORD,
        title="Read what was decided so far",
    )
    async def study_record() -> Result:
        """What was decided so far: the version, purpose, outcome, seal, documents, context,
        answers, what each phase left open, the critic's state, the latest revision and whether it
        is published. Open in every phase: read it in place of searching for an earlier decision."""
        given = await brief(context.app_state, context.workspace_id, actor, questions=True)
        given["phases"] = await run(_phase_summaries)
        published, critique = await phase_inputs(context.app_state, context.workspace_id)
        given["critique"] = critique or "not run"
        given["published"] = published
        async with study_reads(context.app_state, context.workspace_id) as db:
            workspace = await db.get(Workspace, context.workspace_id)
            latest = await latest_revision(db, workspace)
        given["revision"] = None if latest is None else latest.number
        text = json.dumps(given, ensure_ascii=False, sort_keys=True, default=str)
        # one text of decisions and words, never rows: the critic reads the same brief
        return Result({"record": text}, words=["record", text])

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["layers", "charts"],
        title="Read the EDA of the data",
    )
    async def data_eda(layer: str = "") -> Result:
        """The charts of the data, already made by code (structure, columns, quality, relations,
        multivariate, time and groups): each with what it shows, the numbers it draws and the
        findings it rests on. ``layer``: only one of them."""
        story, hidden = await run(lambda r: (service.eda(r), service.concealed(r)))
        charts = [*story["items"], *story["more"]]
        if layer:
            layers = sorted({c["layer"] for c in charts})
            if layer not in layers:
                raise Refused(f"no layer {layer}: one of {', '.join(layers)}")
            charts = [c for c in charts if c["layer"] == layer]
        if context.scope != OPEN:
            # the names and the counts only: an explanation or a summary may hold a value
            layers: dict[str, dict[str, int]] = {}
            for c in charts:
                layers.setdefault(c["layer"], {"n": 0})["n"] += 1
            shown = {c["title"]: {"n": c["n"]} for c in charts}
            return Result({"layers": layers, "charts": shown}, words=[*layers, *shown])
        return Result(
            {
                "layers": story["layers"],
                "charts": [
                    {
                        **{k: c[k] for k in ("layer", "kind", "title", "columns", "n", "part",
                                             "based_on", "held_back")},
                        **({
                            "explanation": c["explanation"],
                            "summary": ((c.get("spec") or {}).get("data") or {}).get("values"),
                        } if hidden.isdisjoint(c["columns"]) else {}),
                    }
                    for c in charts
                ],
            }
        )  # fmt: skip

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        title="Read the source documents",
        current=True,
    )
    async def data_documents(sha256: str = "", start: int = 0, query: str = "") -> Result:
        """The documents that describe the data: a codebook explains in one line what a column of
        figures cannot. Without arguments: each by name and sha256, and the other sheets of the
        workbook. With ``sha256``: its text from ``start`` on; with ``query`` too: the passages
        around that phrase. What it says goes in with data_describe_columns or data_settle_context,
        quoted. A line that holds a row of the data is withheld."""
        if sha256 and query:
            got = await run(lambda r: service.find_in_document(r, sha256, query))
            passages = [{"at": at, "text": text} for at, text in got["passages"]]
            return open_result(context, {**got, "passages": passages})
        if sha256:
            return open_result(
                context, await run(lambda r: service.read_document(r, sha256, start, 0))
            )
        held = await run(lambda r: list(r.items(Document)))
        listed = [{"name": d.name, "sha256": d.sha256, "characters": len(d.text)} for d in held]
        return open_result(context, {"documents": listed, **await other_sheets()})

    async def other_sheets() -> dict[str, Any]:
        """For a workbook: its sheets that read as tables, and the first lines of the others."""
        async with study_reads(context.app_state, context.workspace_id) as db:
            workspace = await db.get(Workspace, context.workspace_id)
            latest = await latest_revision(db, workspace)
            opened = (
                await db.get(PlatformVersion, latest.opened_from_version_id)
                if latest is not None and latest.opened_from_version_id
                else None
            )
            if opened is None or opened.kind != "intake":
                return {}
            siblings = await db.scalars(
                select(PlatformVersion)
                .where(
                    PlatformVersion.parent_version_id == opened.parent_version_id,
                    PlatformVersion.kind == "intake",
                )
                .order_by(PlatformVersion.created_at)
            )
            sheets = [
                {"sheet": v.sheet, "rows": v.row_count, "columns": v.column_names,
                 "version": str(v.id), "open": v.id == opened.id}
                for v in siblings
            ]  # fmt: skip
            original = await db.get(PlatformVersion, opened.parent_version_id)
        documents = await _sheet_documents(context.app_state.file_store, original, opened.sheet)
        if len(sheets) < 2 and not documents:
            return {}
        return {"sheets": sheets, "sheet_texts": documents}

    # ---- what the columns and the data mean ----------------------------------------------------

    async def told(what: str, text: str, **more: Any) -> None:
        await note(what, f"The agent settled: {text}; you may change it.", by=by, **more)

    async def cited_in(given: list[Evidence]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        """The evidence as the record keeps it, and what a statement resting on it rests on
        (``statements.state``): the record that holds the person's words, if an item names one,
        and the passage of a source."""
        items, record, source = [], None, None
        for one in given:
            named = one.ref.strip()
            theirs = named.startswith((ANSWER, RECORD))
            if theirs:
                async with study_reads(context.app_state, context.workspace_id) as db:
                    workspace = await db.get(Workspace, context.workspace_id)
                    held = await said_in(db, workspace, named)
                    row = await db.get(StudyRecord, held) if held else None
                record = record or held
                if named.startswith(RECORD):
                    if row is None or row.workspace_id != workspace.id:
                        continue  # words of another Workspace: the record is their proof
                    one = Evidence(ref=MESSAGE, quote=one.quote or their_words(row))
            items.append(await cites.one(one))
            if not theirs and named != MESSAGE and source is None and items[-1].get("quote"):
                source = items[-1]["ref"], items[-1]["quote"]
        return items, {"record": record, "document": source}

    async def keep(subjects: list[str], aspect, value, on: dict[str, Any], because: str) -> str:
        """Write what is known of ``subjects``; how it stands (``statements.Status``)."""
        async with study_writes(context.app_state, context.workspace_id) as db:
            made = [
                await state(db, context.workspace_id, actor, subject, aspect, value,
                            because=because, **on)
                for subject in subjects
            ]  # fmt: skip
        return made[-1].status if made else ""

    async def describe(item: ColumnItem) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """One item written down: what each of its columns came to, and what it touched."""
        evidence, on = await cited_in(item.evidence)
        said = next((e for e in evidence if e.get("quote")), {})
        sure = item.rests_on == "researcher" and on["record"] is not None
        sure = sure or vouched(item.rests_on, evidence)
        if item.codes and not said:
            raise Refused(
                "a code needs the words of a document or of the researcher that explain it"
            )

        def write(r) -> tuple[dict[str, Any], list[Any]]:
            work = service.cleaning(r)
            if item.measured is not None:
                service.ask_timing(r, item.columns)
            held = {m.column: m for m in meanings(work)}
            out, made = {}, []
            for column in item.columns:
                old = held.get(column)
                other = item.role and not evidence and old and item.role != old.role
                # its time alone may be all there is to say of a column yet
                new = old is None and (item.role or item.measured is None)
                if item.meaning or item.unit or item.day_first is not None or new or other:
                    made.append(propose_meaning(
                        work, column=column, by=by, day_first=item.day_first,
                        meaning=item.meaning or (old.meaning if old else item.reason),
                        role=item.role or (old.role if old else "other"),
                        unit=item.unit or (old.unit if old else None),
                        document_sha256=said.get("ref"), quote=said.get("quote"),
                        assumed=not sure,
                    ))  # fmt: skip
                if item.role and evidence:
                    made.append(confirm_role(work, column, item.role, by, item.reason))
                now = {m.column: m for m in meanings(work)}.get(column)
                out[column] = {"role": now.role, "sourced": now.sourced} if now else {}
                for code in item.codes:
                    kept = service.extract_from_document(
                        r,
                        by,
                        document_sha256=said["ref"],
                        kind="code",
                        content=code.means,
                        quote=said["quote"],
                        columns=[column],
                        code=code.value,
                    )
                    out[column].setdefault("explains", []).extend(kept["findings"])
            return out, made

        out, made = await run(write)
        if item.role and evidence:
            for column in item.columns:
                await told(
                    "role.settled",
                    f"the role of {', '.join(item.columns)} is {item.role}",
                    column=column, evidence=evidence, reason=item.reason, role=item.role,
                )  # fmt: skip
        if item.measured is not None:
            moment = None if item.measured == "not_known" else item.measured
            on = on if sure or moment is None else {}  # words beside an assumption confirm nothing
            stands = await keep(item.columns, "timing", moment, on, item.reason or item.meaning)
            for column in item.columns:
                out[column] |= {"measured": item.measured, "kept_as": stands}
        return out, [ref("columnmeaning", m.id) for m in made]

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        title="Write down what the columns mean",
    )
    async def data_describe_columns(
        items: list[ColumnItem],
    ) -> Result:
        """Write down what the columns are, once the table and its documents are read, every
        column in one call: its meaning, role, unit and codes, and when it was
        measured. Every stage after reads this in place of guessing from the names. The
        structural roles set how rows are split and checked, so the checks run again. The
        researcher reads the whole table once and corrects it: do not ask them column
        by column. When two columns could each name the case (a patient, a visit), which one must
        stay independent is their question. An item that is wrong is refused alone."""
        before = await run(lambda r: roles_of(r, service.cleaning(r).version.id))
        columns, refused, refs = {}, {}, []
        for item in items:
            try:
                made, touched = await describe(item)
            except Refused as error:
                refused[", ".join(item.columns)] = error.reason
                continue
            columns |= made
            refs += touched
        if not columns:
            raise Refused("; ".join(f"{k}: {v}" for k, v in refused.items()) or "no column given")
        stale = await run(lambda r: service.rerun_after_roles(r, before))
        if stale:
            last = await run(lambda r: meanings(service.cleaning(r))[-1].model_dump(mode="json"))
            await service.mark_stale_after_role(
                context.app_state, context.workspace_id, last, stale
            )
        return open_result(
            context,
            {"columns": columns, **({"refused": refused} if refused else {})},
            refs=refs,
        )

    async def no_outcome_card() -> Result:
        title = "Go on with no result to explain or predict yet"
        agreeing = (
            "The work describes the data and looks for patterns in it. You can name the result you "
            "care about at any time later. If you do not agree, name that result now."
        )
        return card(context, agreeing, title)

    async def outcome_waits(arguments) -> bool:
        """That there is no outcome changes what the study is about: it is the researcher's, unless
        a source or their own words say it."""
        given = dict(arguments or {})
        return not given.get("column") and given.get("rests_on") == "assumed"

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=True,
        title="Declare the outcome",
        preview=no_outcome_card,
        waits=outcome_waits,
    )
    async def data_declare_outcome(
        rests_on: Annotated[
            RestsOn,
            Field(
                description="Who says which level is the event or, with none, which column is the "
                "outcome: a document, their own words, or nobody yet."
            ),
        ],
        reason: str,
        column: Annotated[str, Field(description="Left out: the data has no outcome yet.")] = "",
        positive: Annotated[
            str, Field(description="The level counted as the event, as the table writes it.")
        ] = "",
        evidence: list[Evidence] | None = None,
    ) -> Result:
        """Say which column the study wants to explain or predict, and which of its levels counts as
        the event; or that there is none yet. From then on it is hidden from your code until you ask
        for it, and data_seal can keep rows aside. Read the event from the documents, the column's
        meaning or the usual coding, never from the outcome's values; what nobody confirmed is
        recorded as your assumption, with its limitation, and confirming it later lifts that.
        Several outcomes are declared one by one: the cleaning follows the first."""
        cited = await cites.all(evidence or [])
        assumed = not vouched(rests_on, cited)

        def declare(r) -> tuple[Any, int, list[str], Any, bool]:
            work = service.cleaning(r)
            if not column:
                return work.declare_no_outcome(), 0, [], None, False
            before = roles_of(r, work.version.id)
            known = column in work.protected
            held = next((m for m in meanings(work) if m.column == column), None)
            made = None
            if held is None or held.role != "outcome" or not held.confirmed_by:
                made = confirm_role(work, column, "outcome", by, reason)
            late = work.declare_outcome(column, assumed)[1]
            event = None
            if positive and column == work.outcome:
                event = work.declare_positive(positive, assumed)
            stale = [] if known else service.rerun_after_roles(r, before, force=True)
            return made, len(late), stale, event, not known

        made, late, stale, event, fresh = await run(declare)
        if not column:
            return open_result(context, {"outcome": None}, refs=[ref("constraint", made.id)])
        if made is not None:
            await service.mark_stale_after_role(
                context.app_state, context.workspace_id, made.model_dump(mode="json"), stale
            )
        await told(
            "role.settled",
            f"the outcome is {column}"
            + (f", and {event.value} is the event" if event is not None else ""),
            column=column, role="outcome", evidence=cited, reason=reason,
        )  # fmt: skip
        out: dict[str, Any] = {"outcome": column}
        if event is not None:
            out |= {"positive": event.value, "assumed": event.assumed}
            if assumed and not event.assumed and event.value != positive:
                out["not_kept"] = (
                    f"{positive}: {event.value} was confirmed as the event, and an assumption does "
                    "not replace it; ask them if you read it otherwise"
                )
        elif positive:
            out["positive"] = "not kept: the event is that of the first outcome declared"
        if fresh:
            out["sandbox"] = STARTS_AGAIN
        if late:
            out["read_before"] = (
                f"{late} runs of code read {column} before this: every claim stays exploratory"
            )
            await note(
                CLAIM_LOWERED,
                f"{late} runs of code read {column} before it was declared the outcome: the "
                "Workspace's claims are exploratory.",
                column=column,
                claim="exploratory",
            )
        refs = [] if made is None else [ref("columnmeaning", made.id)]
        return open_result(
            context, out, refs=[*refs, *([] if event is None else [ref("constraint", event.id)])]
        )

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        title="Settle the context of the data",
    )
    async def data_settle_context(
        domain: str | None = None,
        evidence: list[Evidence] | None = None,
        certainty: Literal["settled", "uncertain"] | None = None,
        alternatives: list[Alternative] | None = None,
        datasheet: Datasheet | None = None,
        unknowns: list[Unknown] | None = None,
        now_known: Annotated[
            list[str] | None,
            Field(description="The ``what`` of each unknown that is answered now, word for word."),
        ] = None,
        history: Annotated[
            Literal["raw", "cleaned", "unknown"] | None,
            Field(
                description="raw: a source says the file is as collected; cleaned: a source "
                "says it was cleaned, or prior_processing names what was done."
            ),
        ] = None,
        history_evidence: list[Evidence] | None = None,
        prior_processing: list[Operation] | None = None,
        understanding: list[Topic] | None = None,
        compares: Annotated[
            str | None,
            Field(description="The one column whose groups their question sets side by side."),
        ] = None,
        rows: RowsSaid | None = None,
        score: Score | None = None,
        size_that_matters: SizeSaid | None = None,
        reason: str = "",
    ) -> Result:
        """Settle where the data come from and what they are, from the columns, the documents and
        what the researcher said; what you conclude here says what a value can be and what the
        results hold for. It takes no confirmation. A part left out stays as it was, and a topic
        given again replaces that topic; an unknown stays until ``now_known`` names it. A part
        that does not hold is refused alone. The size that matters to them
        (``size_that_matters``) is kept for the whole study, from the first time they say it.
        What nobody can say is concluded so (``unknowns``, low confidence) and goes on as a
        limitation."""
        refused: dict[str, str] = {}

        async def holds(part: str, work) -> Any:
            """What ``work`` gives, None once refused: the other parts of the call are kept."""
            try:
                return await work
            except Refused as error:
                refused[part] = error.reason

        async def cited(part: str, ids: list[str] | None) -> list[str] | None:
            return None if ids is None else await holds(part, cites.all(ids))

        async def topics(items: list[Any] | None, part: str = "") -> list[dict[str, Any]] | None:
            """Each with its evidence; an empty list clears, one refused whole changes nothing."""
            if not items:
                return items
            backed = [(i, await cited(part or i.topic, i.evidence)) for i in items]
            return [{**i.model_dump(), "evidence": e} for i, e in backed if e is not None] or None

        parts = {
            "domain": domain,
            "certainty": certainty,
            "evidence": await cited("evidence", evidence),
            "alternatives": None
            if alternatives is None
            else [a.model_dump() for a in alternatives],
            "datasheet": None if datasheet is None else datasheet.model_dump(exclude_none=True),
            "unknowns": None if unknowns is None else [u.model_dump() for u in unknowns],
            "now_known": now_known,
            "history": history,
            "history_evidence": await cited("history_evidence", history_evidence),
            "prior_processing": await topics(prior_processing, "history_evidence"),
            "understanding": await topics(understanding),
            "compares": compares,
        }
        # a value and its evidence stand or fall together: never the new on what backed the old
        now = await run(service.data_context) or {}
        for (backing, resting), said_by in zip(
            RESTS_ON.items(), (parts["evidence"], history_evidence or prior_processing), strict=True
        ):
            claim = parts[resting[0]] or "unknown"
            if claim not in ("unknown", now.get(resting[0])) and not said_by:
                refused.setdefault(backing, f"a new {resting[0]} comes with the words it rests on")
            if why := refused.pop(backing, None):
                named = [backing, *(p for p in resting if parts[p] is not None)]
                refused[", ".join(named)] = why
                parts |= dict.fromkeys((backing, *resting))
        given = {k: v for k, v in parts.items() if v is not None}
        said = [] if rows is None else await cited("rows", rows.evidence)
        if said is None:
            rows = None

        def settle_rows(r) -> dict[str, Any]:
            made: dict[str, Any] = {}
            if rows.one_row == "one_case":
                made["unit"] = service.one_row_per_case(r, by)
            elif rows.one_row == "unknown":
                made["unit"] = service.unit_unknown(r, rows.reason)
            if rows.in_time_order:
                made["order"] = service.time_order(r, rows.reason, by, said)
            return made

        work = {
            "context": given and (
                lambda r: service.settle_data_context(r, by, reason=reason or None, **given)
            ),
            "rows": rows and settle_rows,
            "score": score and (
                lambda r: service.settle_metric(r, score.metric, score.baseline, score.reason, by)
            ),
        }  # fmt: skip
        made = {k: m for k, w in work.items() if w and (m := await holds(k, run(w))) is not None}
        if size_that_matters is not None:
            size = size_that_matters

            async def size_kept() -> str:
                if size.outcome not in await run(lambda r: list(service.cleaning(r).frame.columns)):
                    raise Refused(f"{size.outcome!r} is not a column: name the outcome column")
                _, on = await cited_in(size.evidence)
                recorded = {"as_recorded": True} if size.as_recorded else {}
                amount = {"amount": size.amount, "unit": size.unit, **recorded}
                return await keep([size.outcome], "size_that_matters", amount, on, size.reason)

            if (held := await holds("size_that_matters", size_kept())) is not None:
                made["size_that_matters"] = held
        if not made:
            raise Refused("; ".join(f"{k}: {v}" for k, v in refused.items())
                          or "nothing to settle: give at least one part")  # fmt: skip
        out: dict[str, Any] = {"refused": refused} if refused else {}
        named = [t["topic"] for t in given.get("understanding", [])]
        if twice := sorted({t for t in named if named.count(t) > 1}):
            out["given_twice_the_last_is_kept"] = twice
        refs = []
        if "size_that_matters" in made:
            out["size_that_matters"] = {"kept_as": made["size_that_matters"]}
        if "context" in made:
            settled = made["context"]["context"]
            await service.mark_stale_after_context(
                context.app_state, context.workspace_id, settled, made["context"]["replaced"]
            )
            out |= {
                "context": settled["id"], "certainty": settled["certainty"],
                "topics_left": [t for t in UNDERSTANDING
                                if t not in {x["topic"] for x in settled["understanding"]}],
                "still_unknown": [x["what"] for x in settled["unknowns"]],
            }  # fmt: skip
            refs.append(ref("datacontext", settled["id"]))
        if rows is not None and "rows" in made:
            if rows.one_row == "one_case":
                refs.append(ref("constraint", made["rows"]["unit"]["id"]))
                await told("unit.settled", "each row is one case", evidence=said,
                           reason=rows.reason)  # fmt: skip
            elif rows.one_row == "unknown":
                refs.append(ref("limitation", made["rows"]["unit"]["id"]))
                await told("unit.unknown", "what one row is cannot be established", evidence=said,
                           reason=rows.reason)  # fmt: skip
            if rows.in_time_order:
                refs.append(ref("constraint", made["rows"]["order"]["id"]))
                await told("order.settled", "the rows are in time order", evidence=said,
                           reason=rows.reason)  # fmt: skip
            out["rows"] = {"one_row": rows.one_row, "in_time_order": rows.in_time_order}
        if score is not None and "score" in made:
            refs.append(ref("limitation", made["score"]["id"]))
            await told("metric.settled", f"{score.metric} against {score.baseline}",
                       metric=score.metric, baseline=score.baseline,
                       reason=score.reason)  # fmt: skip
            out["score"] = made["score"]["text"]
        return open_result(context, out, refs=refs)

    # ---- findings -------------------------------------------------------------------------------

    async def add_one(item: FindingItem) -> list[dict[str, Any]]:
        if item.low is None and item.high is None:
            return [
                await run(
                    lambda r: service.add_finding(
                        r, name=item.name, kind=item.kind, columns=item.columns,
                        evidence_id=item.evidence, reason=item.reason, covers=item.covers,
                        statistics={n.name: n.value for n in item.numbers},
                    )
                )
            ]  # fmt: skip
        cited = None if item.source is None else await cites.one(item.source)
        hidden = await run(lambda r: service.cleaning(r).protected)
        if theirs := [c for c in item.columns if c in hidden]:
            raise Refused(f"{', '.join(theirs)} is the outcome: data_look_at_outcome, look range")
        return [
            await run(
                lambda r, c=column: service.add_range(
                    r, column=c, low=item.low, high=item.high, reason=item.reason,
                    source=range_source(cited, item.reason), evidence=item.evidence,
                )
            )
            for column in item.columns
        ]  # fmt: skip

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        title="Add findings",
    )
    async def data_add_findings(items: list[FindingItem]) -> Result:
        """Add what your own checks found, so that it is decided, treated and handed on like what
        the library found; all you have ready in one call. A finding cites the run that shows it. A
        valid range (an age from 0 to 120) needs no run: give its bounds, set from what the column
        means. What a check already reports is classified, not added again. Nothing is changed in
        the data. An item is refused alone."""
        added, refused = [], {}
        for item in items:
            try:
                for made in await add_one(item):
                    added.append({"id": made["id"], "kind": made["kind"],
                                  "columns": made["columns"],
                                  "counts": made["counts"]})  # fmt: skip
            except Refused as error:
                refused[item.name] = error.reason
        if not added:
            raise Refused("; ".join(f"{k}: {v}" for k, v in refused.items()) or "no finding given")
        return open_result(
            context,
            {"added": added, **({"refused": refused} if refused else {})},
            refs=[ref("finding", x["id"]) for x in added],
        )

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        title="Say what the findings are",
    )
    async def data_classify_findings(items: list[ClassifyItem]) -> Result:
        """Say of each finding what it is, from its evidence, all you looked at in one call: the
        recipe answers the errors, the rest goes on as it is. Look at the rows with your own code
        where the finding alone does not settle it. It is yours to judge; the researcher may correct
        any. An item is refused alone."""

        async def one(item: ClassifyItem, finding_id: str) -> dict[str, Any]:
            evidence = await cites.all(item.evidence) or [{"ref": core_id(finding_id)}]
            made = await run(
                lambda r: service.judge(r, finding_id, item.status, item.reason, evidence, by)
            )
            await told(
                "finding.classified", f"{made['kind']} is {item.status}", finding=made["id"],
                status=item.status, evidence=evidence, reason=item.reason,
            )  # fmt: skip
            return made

        done, refused, refs = {}, {}, []
        for item in items:
            for finding_id in dict.fromkeys(item.finding_ids):
                try:
                    made = await one(item, finding_id)
                except Refused as error:
                    refused[finding_id] = error.reason
                    continue
                done[finding_id] = item.status
                refs.append(ref("finding", made["id"]))
        if not done:
            raise Refused("; ".join(f"{k}: {v}" for k, v in refused.items()) or "no finding given")
        return open_result(
            context, {"classified": done, **({"refused": refused} if refused else {})}, refs=refs
        )

    # ---- the question -----------------------------------------------------------------------

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        asks=asks_for(context.app_state, context.workspace_id),
        waits=waits,
        words=["response", "answer", "chosen", "clarify", "blocked", "next", "method", "choose",
               "defer", "check", "checking", "unchecked"],
        title="Ask you",
    )  # fmt: skip
    async def ask_researcher(
        question: str,
        kind: Literal["method", "fact", "value"],
        context: Context,
        scope: list[str],
        blocks: list[str],
        options: list[Option] | None = None,
        detail: str | None = None,
        follows_check: str | None = None,
        picture: Picture | None = None,
        pick: Pick = "one",
        settles: str | None = None,
    ) -> Result:
        asked = Asked(
            question, kind, context, options or [], list(scope), list(blocks), detail,
            follows_check, settles, picture, pick,
        )  # fmt: skip
        made = await ask_flow.ask(context_of_tool, DATA_ASK, asked)
        return Result(made.data, words=made.words)

    ask_researcher.fn.__doc__ = ASK_DESCRIPTION + EASY
    context_of_tool = context

    # ---- charts -----------------------------------------------------------------------------

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        title="Record a chart",
    )
    async def data_add_chart(run_id: str, spec_json: str) -> Result:
        """Draw what a sentence cannot carry (a shape, a trend, groups side by side), from the
        numbers of one run of yours that did not read the outcome: a Vega-Lite 5 spec made with
        Altair (``chart.to_dict()``). Data inline with fields named as summaries (label, count,
        value), bars from 0, a subtitle with n and the rows read, usermeta.logos with n and part."""
        try:
            spec = json.loads(spec_json)
        except ValueError:
            spec = None
        if not isinstance(spec, dict):
            raise Refused("spec_json is no JSON object: print json.dumps(chart.to_dict())")
        made = await run(lambda r: service.chart(r, core_id(run_id), spec))
        chart = await context.create_object(
            object_kind="data.chart",
            data={"run": data_id(made["run"], context.workspace_id, floor), "spec": made["spec"]},
        )
        return open_result(
            context, {"chart": chart["id"], "values": made["values"]},
            refs=[chart, ref("run", made["run"])],
        )  # fmt: skip

    # ---- the thresholds -------------------------------------------------------------------------

    async def no_such_limit(arguments) -> str | None:
        field, value = str((arguments or {}).get("field") or ""), (arguments or {}).get("value")
        if field not in SETTABLE:
            return f"no limit {field}: one of {', '.join(SETTABLE)}"
        same = value is not None and value == (await run(service.params))["params"][field]
        return f"{field} is {value} already" if same else None

    async def params_card(field: str, value: int | float, reason: str) -> Result:
        now = (await run(service.params))["params"].get(field)
        title = f"{Params.model_fields[field].title}: from {now} to {value}"
        agreeing = (
            "The checks use the new limit from now on, and what the old one found is marked out of "
            "date until it runs again. If you do not agree, the limit stays as it is."
        )
        why = reason.strip() or NO_REASON
        return card(context, agreeing, title, [f"The assistant's reason: {why}"], reason=why)

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=True,
        preview=params_card,
        refuses=no_such_limit,
        title="Change a limit of the checks",
    )
    async def data_propose_params(field: str, value: int | float, reason: str) -> Result:
        """Ask the researcher to change one threshold of the checks when it does not fit this data:
        never to make a finding go away. ``reason`` says in plain words what the limit decides and
        why it does not fit. What the old one made is marked stale."""
        who = f"{reviewer} (proposed by {by})"
        made = await run(lambda r: service.change_param(r, field, value, reason, who))
        stale = await service.mark_stale_after_params(
            context.app_state, context.workspace_id, made["change"], made["computed"]
        )
        return open_result(
            context, {"field": field, "value": value, "marked_stale": stale},
            refs=[ref("paramschange", made["change"]["id"])],
        )  # fmt: skip

    # ---- the handoff ----------------------------------------------------------------------------

    async def not_ready(arguments) -> str | None:
        """Why this revision cannot be handed on, told before the researcher is asked for it."""
        try:
            number = await revision_now((arguments or {}).get("revision"))
        except Refused as refused:
            return refused.reason
        async with context.app_state.session_factory() as db:
            return await refused_now(
                context.app_state, db, await publisher(db), context.study_id,
                context.workspace_id, number,
            )  # fmt: skip

    async def publisher(db) -> Principal:
        """The researcher who approves the card is the one who publishes."""
        return Principal(user=await db.get(User, context.user_id), session=None, raw_secret="")

    async def revision_now(asked: int | None) -> int:
        async with context.app_state.session_factory() as db:
            latest = await latest_revision(db, await db.get(Workspace, context.workspace_id))
        if latest is None:
            raise Refused("no Working Revision to publish yet: propose the recipe first")
        if asked is not None and asked != latest.number:
            raise Refused(f"the latest revision is {latest.number}, not {asked}: ask for it")
        return latest.number

    async def handoff_card(summary: str, revision: int | None = None) -> Result:
        async with context.app_state.session_factory() as db:
            workspace = await db.get(Workspace, context.workspace_id)
            now = await personal_now(db, workspace)
            changed = await changed_since_agreed(
                context.app_state, db, workspace, await revision_now(revision)
            )
        # each opens with its number, which is for the assistant
        asked = await critic.still_asks(context.app_state, workspace)
        left = [text.partition(": ")[2] for text in asked]
        agreeing = (
            "This version of the table is kept and does not change any more; the next step, "
            "choosing the question, works from it with its limits beside it. Your file stays as it "
            "is, and a corrected version can take its place later. If you do not agree, this "
            "version is not handed on and the work here stays open."
        )
        if changed:
            more = f"; and {len(changed) - 8} more" if changed[8:] else ""
            agreeing = (
                "Since the version you agreed to before, this changed: "
                f"{'; '.join(changed[:8])}{more}. {agreeing}"
            )
        # those a step made from one of them are hidden with it; untold while names are unread
        made_of = [] if now.unread else sorted(await run(service.concealed) - now.hidden)
        lists = {"personal": sorted([*now.hidden, *made_of]), "derived": made_of,
                 "unread": sorted(now.unread)}  # fmt: skip
        if lists["personal"]:
            agreeing += (
                " The columns listed as personal data stay hidden from the assistant, since they "
                "name, reach or identify a person"
                + (f"; {', '.join(made_of)}: made from one of them" if made_of else "")
                + ". Whoever uploaded the data or manages the project can add one or take one off "
                "the list here."
            )
        if now.unread:
            agreeing += (
                " Nobody has said yet whether these columns hold personal data: "
                f"{', '.join(lists['unread'])}. If you uploaded the data or manage the project, "
                "add those that do to the list: by agreeing you say that the others hold none. "
                "Anybody else hands the data on by agreeing, and these columns stay hidden from "
                "every assistant until one of those people has said it."
            )
        agreeing += (
            " A column named later is left out from then on; what was made from it, recorded or "
            "said before stays. What people write or attach is not searched for personal values."
        )
        made = card(context, agreeing, asks=left, **({"not_settled": left} if left else {}))
        words = [*made.words, *lists, *(c for held in lists.values() for c in held)]
        return dataclasses.replace(made, data={**made.data, **lists}, words=words)

    async def holding(db, columns: list[str], datasets: list[str]) -> list[PlatformVersion]:
        """Every source that has one of the hidden ``columns``, or a refusal: a column is hidden
        by its name wherever it stands, so one source left out would keep it hidden. They are
        named in the call, for the yes to hold for those on the card and no data changed since."""
        wanted = set(columns)
        hidden = (await personal_now(db, await db.get(Workspace, context.workspace_id))).withheld
        if not wanted or (other := sorted(wanted - hidden)):
            raise Refused(f"not hidden: {', '.join(other)}" if wanted else "name the columns")
        who = await publisher(db)
        _, membership = await require_project_access(db, who, context.study_id)
        found = {}
        for version in await versions_now(db, context.workspace_id):
            if wanted & set(await personal_columns.columns_of(db, version)):
                source = await db.get(Dataset, version.dataset_id)
                if not personal_columns.can_edit(source, who, membership):
                    raise Refused(personal_columns.STEWARD_ONLY)
                found[source.name] = version
        if set(datasets) != set(found):
            raise Refused(f"the datasets that have them are: {', '.join(sorted(found)) or 'none'}")
        return list(found.values())

    async def cannot_open(arguments) -> str | None:
        """Why the researcher cannot open these columns here, told before they are asked."""
        asked = arguments or {}
        async with context.app_state.session_factory() as db:
            try:
                await holding(db, asked.get("columns") or [], asked.get("datasets") or [])
            except Refused as why:
                return str(why)
        return None

    async def open_card(columns: list[str], datasets: list[str], why_text: str) -> Result:
        named, source = ", ".join(columns), " and ".join(datasets)
        return card(
            context,
            f"What it is for: {why_text.strip()} If you agree, the values of {named} in {source} "
            "are shown to the assistant and to its computations from now on, in this project's "
            "work with this data. Do not agree when they name, reach or identify a person. If you "
            "do not agree, they stay hidden and the study says what it could not do without them.",
            title=f"Use {named} of {source}, hidden until now as personal data",
            columns=list(columns),
        )

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=True,
        preview=open_card,
        refuses=cannot_open,
        title="Use a column hidden as personal data",
    )
    async def data_open_columns(columns: list[str], datasets: list[str], why_text: str) -> Result:
        """Ask the researcher, on one card, to let you use columns hidden as personal data that the
        study cannot do without, such as the code that tells which rows are one person's. Their
        words in a chat open nothing: this card does, at once. ``datasets``: the names of all the
        datasets that have them (a wrong one is answered with the right names). ``why_text``: what
        cannot be answered without them, as the researcher reads it on the card."""
        async with study_writes(context.app_state, context.workspace_id) as db:
            await personal_columns.answered(
                db, await publisher(db), context.study_id,
                await holding(db, columns, datasets), frozenset(columns), frozenset(), [],
            )  # fmt: skip
        return open_result(context, {"opened": columns, "next": READ_AGAIN})

    async def needs_the_researcher(arguments: dict[str, Any]) -> bool:
        """The first version waits for the researcher. A correction of it does not when they
        approved every step it adds, which they agreed to there for the whole study, nor does a
        revision published before: as long as all else that is new explains it
        (``changed_to_agree``)."""
        number = await revision_now((arguments or {}).get("revision"))
        async with context.app_state.session_factory() as db:
            workspace = await db.get(Workspace, context.workspace_id)
            corrected = await corrected_by_the_researcher(db, workspace, number)
            if not corrected and await published_of_revision(db, workspace, number) is None:
                return True
            return bool(
                await changed_since_agreed(context.app_state, db, workspace, number, corrected)
            )

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=True,
        preview=handoff_card,
        refuses=not_ready,
        waits=needs_the_researcher,
        title="Pass the prepared data to the next step",
    )
    async def data_request_handoff(summary: str, revision: int | None = None) -> Result:
        """Ask the researcher to hand on the latest version, the one every next stage builds on,
        once it is verified and the report is written. ``summary`` is what they decide on: what you
        checked and found in each column ("nothing wrong" too), what you repaired, what you left as
        it is and why, what stays open and what that means for their use; not when a column is
        known, which is asked beside this card. A correction whose every
        step they approved goes on without a card, and so does a table they agreed to before with
        only an explanation added: then say in one line what was added and that the table is the
        same (``changed`` is empty). A refusal says what to repair. Once it is
        published (``version``, or ``unchanged`` when nothing new was to hand on), end the turn with
        a short summary of it and its limits, from this result."""
        number = await revision_now(revision)
        async with context.app_state.session_factory() as db:
            workspace = await db.get(Workspace, context.workspace_id)
            changed = await changed_since_agreed(context.app_state, db, workspace, number)
            try:
                version, made = await publish_revision_as(
                    context.app_state, db, await publisher(db), context.study_id,
                    context.workspace_id, number, "", None,
                )  # fmt: skip
            except APIError as error:
                raise Refused(error.message) from error
        # what the summary rests on: the label and the limits the version carries
        quality = version.quality_label or {}
        return open_result(
            context,
            {
                "version": str(version.id), "revision": number, "unchanged": not made,
                **({} if changed is None else {"changed": changed}),
                "label": quality.get("text"),
                "limitations": [str(x.get("text")) for x in quality.get("limitations") or []],
            },
            refs=[objects.ref("dataset_version", str(version.id), None)],
        )  # fmt: skip

    # ---- the report ---------------------------------------------------------------------------

    async def overview() -> dict[str, Any]:

        async with context.app_state.session_factory() as db:
            workspace = await db.get(Workspace, context.workspace_id)
        found = await gathered(context.app_state, workspace, actor, withheld=True)
        if not found:
            raise Refused("no data version is read yet: there is nothing to report")
        return found["overview"]

    # ---- choosing and taking in a dataset ---------------------------------------------------

    def fetcher() -> fetch.Fetcher:
        state = context.app_state
        settings = getattr(state, "settings", None)
        return fetch.Fetcher(
            hosts=tuple(getattr(state, "workspace_data_hosts", None) or fetch.DEFAULT_HOSTS),
            max_bytes=getattr(settings, "dataset_max_upload_bytes", 200 * 1024 * 1024),
            transport=getattr(state, "workspace_data_transport", None),
            resolver=getattr(state, "workspace_data_resolver", None),
        )

    async def search(name: str) -> list[fetch.Candidate]:
        found: list[fetch.Candidate] = []
        try:
            found += await asyncio.to_thread(fetch.openml_search, name)
        except Exception:  # noqa: BLE001 - a catalogue that does not answer leaves the other
            pass
        try:
            found += await fetch.uci_search(fetcher(), name)
        except fetch.FetchRefused:
            pass
        return found

    async def candidate(key: str) -> tuple[fetch.Candidate, str]:
        source, _, dataset_id = key.partition(":")
        try:
            if source == "openml":
                return await asyncio.to_thread(fetch.openml_described, dataset_id)
            if source == "uci":
                return await fetch.uci_candidate(fetcher(), dataset_id)
        except fetch.FetchRefused as error:
            raise Refused(error.reason) from error
        raise Refused("a dataset is named openml:<id> or uci:<id>")

    async def tables_of(found: fetch.Candidate) -> tuple[fetch.Fetcher, Any, list[str]]:
        if not found.url:
            raise Refused("the catalogue gives no file for this dataset: take another candidate")
        getter = fetcher()
        try:
            got = await getter.get(found.url)
        except fetch.FetchRefused as error:
            raise Refused(error.reason) from error
        return getter, got, fetch.tables_in(got.data)

    async def candidates_known() -> dict[str, dict[str, Any]]:
        async with study_reads(context.app_state, context.workspace_id) as db:
            rows = await db.scalars(
                select(StudyRecord)
                .where(
                    StudyRecord.workspace_id == context.workspace_id,
                    StudyRecord.object_kind == "data.candidates",
                )
                .order_by(StudyRecord.seq.asc())
            )
            return {
                c["key"]: c
                for row in rows
                for c in ((row.payload or {}).get("data") or {}).get("candidates", [])
            }

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        title="Search OpenML and UCI for {name}",
    )
    async def data_search(name: str) -> Result:
        """Search the public catalogues OpenML and UCI by name: each candidate's key, size and
        licence."""
        found = [c.as_dict() for c in await search(name)]
        made = await context.create_object(
            object_kind="data.candidates", data={"name": name, "candidates": found}
        )
        return open_result(context, {"candidates": found}, refs=[made])

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["next"],
        title="Review the research goal",
    )
    async def data_review_goal(reason: str, suggestion: str) -> Result:
        """When the pinned dataset conflicts with the goal, request a goal correction or stop.
        Explain the mismatch and propose a short compatible goal using the recorded target.
        Do not include row values. End the turn immediately after this request."""
        if not reason.strip() or not suggestion.strip() or len(suggestion) > 2000:
            raise Refused("Supply a reason and a proposed research goal of up to 2000 characters.")
        await note("data.goal_review", "Research goal needs review.",
                   reason=reason.strip()[:800], suggestion=suggestion.strip())  # fmt: skip
        return Result({"next": "End this turn and wait for the researcher's choice."})

    async def take_in_card(key: str, reason: str, table: str = "") -> Result:
        """What the researcher chooses between, before anything is downloaded into the project."""
        known = await candidates_known()
        shown = known[key]
        agreeing = (
            f"{shown['name']} is downloaded into the project with its source and licence, and this "
            "work reads it from then on. If you do not agree, nothing is added to the project."
        )
        kept = ("key", "name", "rows", "columns", "license")
        candidates = [{k: c.get(k) for k in kept} for c in known.values()]
        lines = [
            f"{'The one proposed' if c['key'] == key else 'Another'}, {c['name']}: "
            f"{c['rows'] or 'unknown'} rows, {c['columns'] or 'unknown'} columns, "
            f"licence {c['license'] or 'not said'}"
            for c in candidates
        ]
        why = reason.strip() or NO_REASON
        lines.append(f"The assistant's reason: {why}")
        title = f"Use the public dataset {shown['name']}"
        return card(context, agreeing, title, lines, candidates=candidates, reason=why)

    def held_by(tables: list[str], table: str) -> None:
        if table and table not in tables or len(tables) > 1 and not table:
            raise Refused(
                f"the package holds these tables: {', '.join(tables) or 'one, with no name'}. Name "
                "the one the question needs in table"
            )

    async def no_card_yet(arguments) -> str | None:
        """Why this cannot be taken in as asked, told before the researcher chooses."""
        async with study_reads(context.app_state, context.workspace_id) as db:
            current = await runs.open_run(db, context.workspace_id)
        if current is not None and (current.data.get("plan") or {}).get("fresh_data"):
            return "this Run uses its selected dataset; start another Run to use different data"
        given = dict(arguments or {})
        key, table = str(given.get("key") or ""), str(given.get("table") or "")
        known = await candidates_known()
        if key not in known:
            return f"search first; the candidates are: {', '.join(known) or 'none'}"
        if not key.startswith("uci:"):  # the other catalogue gives one table
            return None
        try:
            found, _ = await candidate(key)
            held_by((await tables_of(found))[2], table)
        except Refused as refused:
            return refused.reason
        return None

    async def choice_waits(arguments) -> bool:
        """Which data the study is about is theirs, unless they named this one."""
        key = str((arguments or {}).get("key") or "")
        return not await answered(context.app_state, context.workspace_id, key)

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=True,
        preview=take_in_card,
        waits=choice_waits,
        refuses=no_card_yet,
        title="Use this public dataset",
    )
    async def data_take_in(
        key: str,
        reason: Annotated[
            str, Field(description="Why this one fits and the others less: size, columns, licence.")
        ],
        table: Annotated[str, Field(description="Which, when the package holds several.")] = "",
    ) -> Result:
        """Take a candidate of data_search into the project and run the checks. The researcher
        chooses on a card that shows the candidates. A Workspace already open reads the new table
        from then on, with no step carried over."""
        known = await candidates_known()
        found, description = await candidate(key)
        getter, got, tables = await tables_of(found)
        data, filename = got.data, f"{found.name}.csv"
        if found.source == "openml" and urlsplit(got.url).path.lower().endswith(".arff"):
            filename = f"{found.name}.arff"
        held_by(tables, table)
        if tables:
            chosen = table or tables[0]
            try:
                data = fetch.member(got.data, chosen, getter.max_bytes)
            except fetch.FetchRefused as error:
                raise Refused(error.reason) from error
            filename = chosen.rsplit("/", 1)[-1]
        choice = await context.create_object(
            object_kind="data.choice",
            data={"chosen": key, "candidates": list(known.values()), "reason": reason},
        )
        version_id, data, filename = await _take_in(
            context, found, got, data, filename, chosen_table=table
        )
        # nothing of the new table is shown before its own permission and column names are read
        context.scope = STRICT
        page = await fetch.description_page(getter, found)
        checks = await run(
            lambda r: _checked(r, data, filename, str(version_id), found, description, page)
        )
        async with study_reads(context.app_state, context.workspace_id) as db:
            workspace = await db.get(Workspace, context.workspace_id)
        sees, note = await may_see(context.app_state, workspace, context.user_id)
        context.scope = sees["scope"]
        return open_result(
            context,
            {
                "version": str(version_id),
                "table": filename,
                "tables": tables,
                **checks,
                **({"personal_columns": note} if note else {}),
            },
            refs=[choice, objects.ref("dataset_version", str(version_id), 1)],
        )

    return [
        *report.tools("data", overview, context, report.SECTIONS),
        data_columns,
        data_eda,
        study_record,
        data_documents,
        data_describe_columns,
        data_declare_outcome,
        data_settle_context,
        data_add_findings,
        data_classify_findings,
        ask_researcher,
        data_review_goal,
        data_add_chart,
        data_propose_params,
        data_open_columns,
        data_request_handoff,
        data_search,
        data_take_in,
    ]


async def phase_inputs(app_state, workspace_id: UUID) -> tuple[bool, str | None]:
    """What the phases need beside the core record: whether a version published from the
    Workspace's recipe is active, and the state of the independent critique."""

    async with study_reads(app_state, workspace_id) as db:
        workspace = await db.get(Workspace, workspace_id)
        latest = await latest_revision(db, workspace)
        # the version as it stands now: one handed on before a later step is not it
        published = latest is not None and await published_from_recipe(db, workspace, latest.number)
    found = await critic.state_of(app_state, workspace)
    return published, None if found is None else found["state"]


def phase_access(app_state, workspace: Workspace, actor: Actor) -> PhaseAccess:
    """How the platform's phase service reaches the data Workspace's record: through its job
    queue (one operation at a time per Workspace, what it appends written), with whether a
    version is published and the state of the critique; a move carries each unmet condition as
    a limitation; the checks still to answer follow the phase text."""

    async def run(work, *, write: bool):
        published, critique = await phase_inputs(app_state, workspace.id)
        return await jobs_of(app_state).run(
            app_state, workspace.id, lambda r: work(r, service.phase_rows(r, published, critique)),
            actor,
        )  # fmt: skip

    async def note() -> str:
        return await answer_check.open_text(app_state, workspace.id)

    return PhaseAccess(run, moved=service.carry, note=note)


#: What the model is told when it answered in the handoff phase and nothing is
#: published: a refusal it read is work left, not the end of the walk.
HANDOFF_ON = (
    "The study is at the handoff and this version is not published yet. Go on: repair what "
    "refused it, then request the handoff (data_request_handoff). Ask what only the researcher "
    "holds when it clears a blocker; the rest they did not say is a limitation on its card."
)
#: What the model is told once the version is published with no report of it
REPORT_ON = (
    "The version is published and the study has no report yet. Read what it found with "
    "data_overview and write the report with data_write_report, then end the turn."
)


async def _published(app_state, workspace_id: UUID, *, none_yet: bool = True) -> bool:
    """Whether the latest Working Revision of the Workspace is published; ``none_yet`` when it
    has no revision."""
    async with app_state.session_factory() as db:
        workspace = await db.get(Workspace, workspace_id)
        latest = await latest_revision(db, workspace)
        if latest is None:
            return none_yet
        return bool(await published_from_recipe(db, workspace, latest.number))


async def _reported(app_state, workspace_id: UUID) -> bool:
    async with study_reads(app_state, workspace_id) as db:
        found = await db.scalar(
            select(StudyRecord.id)
            .where(
                StudyRecord.workspace_id == workspace_id,
                StudyRecord.object_kind == report.kind_of("data"),
            )
            .limit(1)
        )
    return found is not None


async def check_deferred(
    app_state, workspace: Workspace, user_id: UUID, asked: Mapping[str, Any], text: str
) -> str | None:
    """Have the critic check an answer of fact given after the question was left for later, as
    it checks one given on the card. None when no model can: the answer stands unchecked."""
    from management.workspace.configuration import agent_model
    from management.workspace.turns import WorkspaceContext

    try:
        agent = await agent_model(app_state, workspace.id, Role.ASSISTANT)
        sees, _ = await may_see(app_state, workspace, user_id)
        context = WorkspaceContext(
            app_state=app_state, workspace_id=workspace.id, study_id=workspace.project_id,
            kind=workspace.kind, user_id=user_id, role=str(Role.ASSISTANT), model=agent.name,
            **sees,
        )  # fmt: skip
        seen = (asked.get("context") or {}).get("seen") or ""
        return await answer_check.start(
            context, ANSWER_CHECK, question=str(asked.get("question")), answer=text, seen=seen
        )
    except APIError:  # the answer is kept already: no model must not undo it
        return None


async def close_declined(
    app_state, workspace_id: UUID, user_id: UUID, calls: Sequence[tuple[str, Mapping[str, Any]]]
) -> None:
    """The change whose approval the researcher declined is rejected on the record, in their name:
    left proposed, ``hanging_of`` had the agent ask for it again without end. Of several on one
    card none is theirs to take: which one, the agent asks."""
    for name, given in calls:
        asked = given.get("approve") or []
        if name != "data_decide" or len(asked) != 1:
            continue
        reason = str(given.get("said") or "the researcher declined it")
        with contextlib.suppress(CleaningError):  # decided already, or no such proposal
            await jobs_of(app_state).run(
                app_state,
                workspace_id,
                lambda r, one=str(asked[0]), why=reason: service.refuse(r, one, str(user_id), why),
                Actor("user", user_id),
            )


def hanging_of(app_state, workspace_id: UUID, actor: Actor, phase=None, until: str | None = None):
    """What the model is told when it answered with work left: the changes it proposed that nobody
    decided, then, at the handoff, what the critic's weighty points still ask; before the handoff,
    once in each phase, to go on or say why not (``GO_ON_OR_SAY``), up to the phase the Run was
    started for (``until``). None when nothing is left to do in the turn."""
    say = once_a_phase()

    async def hanging() -> str | None:
        waiting = await jobs_of(app_state).run(app_state, workspace_id, service.undecided, actor)
        if waiting:
            return (
                f"These changes are proposed and nobody decided them: {', '.join(waiting)}. Call "
                "data_decide with all of them in one call before the turn ends; what is the "
                "researcher's waits for them on one card. If they declined that card, ask which "
                "one they would change."
            )
        if phase is None:
            return None
        now = phase()
        now = await now if inspect.isawaitable(now) else now
        if now is None:
            return None
        if now.key != "handoff":
            # published by hand before the walk ended: a turn that answered a request is done
            if await _published(app_state, workspace_id, none_yet=False):
                return None
            if until in PLAN.keys and PLAN.keys.index(now.key) >= PLAN.keys.index(until):
                return None
            return say(now.key)
        if await _published(app_state, workspace_id):
            return None if await _reported(app_state, workspace_id) else REPORT_ON
        async with study_reads(app_state, workspace_id) as db:
            workspace = await db.get(Workspace, workspace_id)
        left = await critic.still_asks(app_state, workspace)
        if not left:
            return HANDOFF_ON
        return (
            "Before the handoff, answer these points of the independent critic: repair what is "
            "right, show with a run what is wrong, or say what it takes that this data does not "
            f"have (answer_review): {' | '.join(left)}. {HANDOFF_ON}"
        )

    return hanging


def _checked(record, data, filename, version_id, found, description, page) -> dict[str, Any]:
    if record.steps is not None:
        if filename != TABLE_NAME:
            raise CleaningError(
                "the file is kept in the project, but no table could be read in it: this Workspace "
                "still reads the data it was opened on"
            )
        service.read_from(record, version_id, found.target, found.name)
    checked = service.run_checks(
        record, data, filename, version_id, outcome=found.target, positive=None
    )
    if description:
        add_document(record, f"{found.key} description", description, DOCUMENT_SOURCE)
    if page is not None:
        try:
            text = extract_text("page.html", page.data)
            add_document(record, f"{found.key} page", text, DOCUMENT_SOURCE, page.sha256)
        except CleaningError:
            pass  # a page without text, or too long to keep: the data are taken in all the same
    latest = service.latest(record)
    return {"rows": latest.rows, "findings": checked["findings"]}


async def _take_in(
    context, found, got, data: bytes, filename: str, *, chosen_table: str
) -> tuple[UUID, bytes, str]:
    """The file as a version of a project dataset, by the Platform's intake (the raw file, then
    its Intake): the URL, the date, the hash and the licence in its source. The version the
    Workspace reads, with its table: the Intake when the core built one, else the raw file."""
    state = context.app_state
    store = state.file_store
    async with state.session_factory() as db:
        name = f"{found.name} ({found.key})"[:200]
        settings, dataset_id = await upload_target(db, context.study_id, name)
        await db.rollback()
        csv = await receive_csv(
            filename,
            io.BytesIO(data),
            store,
            uuid4(),
            context.study_id,
            dataset_id,
            state.settings.dataset_max_upload_bytes,
            settings,
        )
        csv = dataclasses.replace(
            csv,
            source_type="public",
            source_details={
                "source": found.source,
                "record_id": found.id,
                "version": found.version,
                "file_url": got.url,
                "fetched_at": got.fetched_at,
                "sha256": got.sha256,
                "license": found.license,
                "table": chosen_table or None,
            },
            audit_details={"source": found.source, "record_id": found.id, "file_url": got.url},
        )
        # After the rollback, which expires what the session held, as the public import does.
        creator = await db.get(User, context.user_id)
        principal = Principal(user=creator, session=None, raw_secret="")
        _, version, _ = await create_dataset_with_version(
            db,
            store,
            project_id=context.study_id,
            principal=principal,
            dataset_id=dataset_id,
            name=name,
            description=None,
            csv=csv,
            request_id=None,
        )
        # a workbook has an Intake per sheet: the first is opened, the others stay listed
        intake = await db.scalar(
            select(PlatformVersion)
            .where(
                PlatformVersion.parent_version_id == version.id, PlatformVersion.kind == "intake"
            )
            .order_by(PlatformVersion.created_at)
            .limit(1)
        )
        if intake is None:
            return version.id, data, filename
        return intake.id, await cached_parent(state, db, intake), TABLE_NAME
