"""The data agent's own tools, beside the cleaning tools of ``tools``: findings with evidence,
rejections, the column dictionary, questions to the researcher, and choosing and taking in a
public dataset.

- A finding of the agent and a rejection need evidence on the same data version (a run of the
  sandbox that ended ok, or a finding of the library). The core refuses otherwise and the model
  gets why. A number of their text that the evidence does not give is warned about
  (``NumberWarning``), not refused.
- A rejection is written at once (no approval); the researcher takes it back by a route.
- ``ask_researcher`` follows Question -> Context -> Options -> Explanation -> Response. Its kind
  is ``self_answerable`` (refused: find it yourself), ``method`` (the agent chose; it does not
  wait, the researcher may change it later), ``fact`` (only the data's source knows: asked in
  plain words) or ``value`` (a goal or a value: a recommended option and each option's
  consequence). A question already answered in this Workspace is refused with its answer. The
  response is one of four: ``choose``, ``answer`` (Other: "I don't know" too, and the agent then
  decides what the goal and the evidence best support, under its own name, and explains it),
  ``clarify`` (the agent answers, then asks again) or ``defer`` (the question stays open and the
  tools that depend on it are refused until it is answered). An answer of fact is
  checked by the independent critic against the documents and the data (``answer_check``);
  a contradiction comes back with its evidence and the answer is never overwritten.
- The agent settles a column's role (``data_confirm_role``) and when a column is known
  (``data_settle_timing``) itself, with evidence; the researcher corrects either by a route, and
  the record keeps who settled (``agent:<role>``) apart from who corrected.
- A chart the agent writes (a Vega-Lite spec, made with Altair in the sandbox) rests on one run:
  it must keep the honesty rules and the pinned schema, and draw only the run's numbers. A chart
  of the outcome is the gate's own (``outcome_view``): it needs the researcher's prediction,
  asked with ``ask_researcher`` first; without an answer no spec comes back.
- The search and the metadata come from the catalogues' APIs; the choice is a decision (it always
  waits); the download runs in management through ``fetch`` and the Platform's intake of public
  datasets, refused while the search or the package leaves the version to pick unanswered.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import inspect
import io
import json
import logging
import re
from collections.abc import Mapping, Sequence
from pathlib import PurePosixPath
from typing import Annotated, Any, Literal
from urllib.parse import urlsplit
from uuid import UUID, uuid4

from fastapi.concurrency import run_in_threadpool
from logos_agent import (
    Option,
    Refused,
    Result,
    Role,
    ToolSpec,
    tool,
)
from logos_agent.questions import EASY, Context, Pick, Picture
from logos_data.objects import Document, PhaseSummary
from logos_dataset.cleaning import OUTCOME_FREE, CleaningError
from logos_dataset.context import add_range_check, resolve
from logos_dataset.coverage import CATALOGUE
from logos_dataset.dictionary import (
    add_document,
    confirm_role,
    extract_text,
    propose_meaning,
    roles_of,
)
from logos_dataset.explain import SENTENCES
from logos_dataset.rebuild import readable_from_bytes
from pydantic import BaseModel, Field
from sqlalchemy import select

from management.core.sessions import Principal
from management.datasets.dataset_ingest import create_dataset_with_version, upload_target
from management.datasets.intake import raw_bytes
from management.datasets.models import DatasetVersion as PlatformVersion
from management.datasets.service import receive_csv
from management.identity.models import User
from management.workspace import answer_check, objects, report
from management.workspace import ask as ask_flow
from management.workspace.ask import (  # noqa: F401 - names other modules read here
    ASK,
    CLAIM_LOWERED,
    CLARIFIED,
    DEFERRED,
    METHOD_CHOSEN,
    RESOLVED,
    Answered,
    Asked,
    AskPlan,
    answer_given,
    answered,
    blocked_of,
    open_questions,
    waits,
)
from management.workspace.data import fetch, service
from management.workspace.data.brief import brief
from management.workspace.data.jobs import KNOWN, jobs_of
from management.workspace.data.lifecycle import (
    corrected_by_the_researcher,
    latest_revision,
    published_from_recipe,
)
from management.workspace.data.tables import TABLE_NAME, cached_parent
from management.workspace.exposure import OPEN
from management.workspace.models import StudyRecord, Workspace
from management.workspace.phases import PhaseAccess
from management.workspace.record import (
    Actor,
    append_record,
    core_id,
    study_reads,
    study_writes,
)
from management.workspace.run_scope import data_floor

#: The kind of a finding of the agent: the library's word for it when there is one, so one thing
#: has one name in the record. Read from the library's own templates, never copied.
KIND = (
    "The kind of the finding. When it is a kind the library reports, use the library's word: "
    + ", ".join(k for k in SENTENCES if k not in ("clear", "skipped"))
    + ". Otherwise a short snake_case name of your own."
)
#: where the agent looks before it asks what it could find itself
SOURCES = (
    "data_documents: the source documents, quoted word for word",
    "the findings and the column profile of the library's checks",
    "your own code in the sandbox, on the data version",
)
ASK_DESCRIPTION = """Ask the researcher, framed as Question -> Context -> Options -> Explanation.
For newly written text use concise English: a dataset brief is 2-3 sentences; an explanation
or recommendation is 1-2 sentences; a limitation is 1-2 sentences; a response to a critic
is up to 2 sentences. When summarizing EDA, lead with up to 3 observations, state their row
scope, and do not claim causation from association. Preserve uncertainty, evidence, dissent,
alternatives and rationale; these lengths guide wording and never justify omitting them.
``kind``: ``self_answerable`` (you could find it yourself: this is refused, look it up), ``method``
(you choose how to do something: give your choice as the recommended option; it does not wait,
the researcher is told and may change it later), ``fact`` (only the data's source knows it) or
``value`` (a goal or a value: options with the recommended one and each one's consequence).
``context``: what you saw that leads to the question, with the ids of the records (findings,
runs, documents). ``explanation``: why the researcher, not you, must decide. ``detail``: the
question explained: what is asked, why it matters for the
result, what each option changes in practice, with counts from the data as examples (never row
values); short. ``scope``: the columns the question is about. ``blocks``: the tools that must
wait if they leave it for later.

The researcher chooses, never types: a ``fact`` or ``value`` question offers two or more specific
options, each with its consequence and exactly one recommended; the card adds "Other" for their
own words, so never make an option "I will say it myself" or "I don't know". The recommended
option is the one you would take: when they answer that they do not know, decide it yourself on
the evidence, as your decision, with why and what would change it; not knowing is not a no.

Ask only what changes the result and that neither the documents nor the data can settle: each
question costs the researcher time that research should have. When you can decide from the goal
and the evidence, decide, say it as a ``method`` (it does not wait) and go on.
Ask for context, not technical classification: ask what the researcher knows and settle the
technical class (the domain, a column's role, why values are missing, whether a value leaks the
outcome) yourself, with evidence.
Right: "Where does this data come from, and what is one row?" / "When is this value written down:
before or after the moment you want to predict?"
Wrong: "Is the missingness MCAR, MAR or MNAR?" / "Is this a leakage feature?" / "What is the role
of column y?"
One thing in one question, and never again a thing they have answered: when a document says other
than they do, ask about that difference alone.
Right: "We can compare stones of the same size, but not what nobody wrote down."
Wrong: "Unrecorded selection may bias the comparison" / "supports a causal estimate" /
"exploration rows" / "sealed for confirmation" / "revision 7".
Recommend the option the evidence supports. "Unclear, keep as it is" is the recommended option
only when the evidence is truly split: a measurement that shows the defect (rows equal on every
column, values exactly x1000 away from the rest) supports the repair.
A question already answered in this Workspace is refused with its answer: do not ask it again.
When the critic found an answer at odds with the documents or the data, ask again in new words
about the context and set ``follows_check`` to that check's id (your instructions give it)."""


def _graded(cleaning, evidence: list[dict[str, Any]]) -> str:
    """``sourced`` when a quote or the researcher's answer backs it, else ``measured``. A run
    cited must have ended ok on this data version without reading the outcome: a measurement that
    read the outcome is no evidence for cleaning."""
    for item in evidence:
        ref = str(item.get("ref", ""))
        if ref.startswith("run-"):
            run = cleaning._evidence(ref.split("~", 1)[0])
            if getattr(run, "reads_outcome", False):
                raise CleaningError(
                    f"run {ref} read the outcome: it is no evidence for cleaning. {OUTCOME_FREE}"
                )
    sourced = any(
        item.get("quote") or str(item.get("ref", "")).startswith("answer:") for item in evidence
    )
    return "sourced" if sourced else "measured"


def _looked(evidence: list[dict[str, Any]]) -> bool:
    """Whether the evidence holds something looked at beyond the findings themselves: a run of
    the agent's, a quote of a source or the researcher's answer."""
    return any(
        str(item.get("ref", "")).startswith(("run-", "answer:")) or item.get("quote")
        for item in evidence
    )


class MeaningItem(BaseModel):
    """One column of ``data_propose_meaning``: its meaning, role and unit, and the document
    (its sha256, or ``message`` for the researcher's own message) with the words that say so."""

    column: str
    meaning: Annotated[str, Field(description="Meaning in 5-12 English words; retain uncertainty.")]
    role: str
    unit: str = ""
    document: str = ""
    quote: str = ""


class TimingItem(BaseModel):
    """One column of ``data_settle_timing``: whether it is known before the outcome, with the
    evidence (as for data_confirm_role) and why. ``sure``: false when nothing says when the value
    is written and you judged it by what the column most likely means."""

    column: str
    known_before: bool
    sure: bool
    evidence_json: str
    reason: str


class RangeItem(BaseModel):
    """One column of ``data_add_range_check``: the bounds, where they come from, the run that
    counted the values outside and why."""

    column: str
    evidence: list[str]
    source_json: str
    reason: str
    low: float | None = None
    high: float | None = None
    counts_json: str = "{}"


class FindingItem(BaseModel):
    """One finding of ``data_add_finding``: its name, kind, columns, evidence and reason."""

    name: Annotated[str, Field(description="Finding title in 3-8 English words.")]
    kind: Annotated[str, Field(description=KIND)]
    columns: list[str]
    evidence: list[str]
    reason: Annotated[
        str, Field(description="Explanation in 1-2 English sentences, with uncertainty.")
    ]
    statistics_json: str = "{}"
    covers: Annotated[
        Literal[tuple(CATALOGUE)] | None,  # type: ignore[valid-type]
        Field(
            description="The kind of error of the coverage card (data_coverage) your check looked "
            "for, when it is one the library left unchecked: the card then counts it checked by "
            "your run, whatever it found."
        ),
    ] = None


class ClassifyItem(BaseModel):
    """One finding of ``data_classify_finding`` with its class, reason and evidence; ``also``:
    other findings the same class, reason and evidence decide, each classified on its own."""

    finding_id: str
    status: Literal["error", "signal", "unknown"]
    reason: str
    evidence_json: str
    also: list[str] = []


class ExtractItem(BaseModel):
    """One thing a source document says, for ``data_extract_from_document``."""

    sha256: str
    kind: Literal["column_meaning", "unit", "code", "timing", "sampling", "collection", "other"]
    content: str
    quote: str
    columns: list[str] = []
    role: str = ""
    unit: str = ""
    code: str = ""


DOCUMENT_SOURCE = "catalogue"
ANSWER_SOURCE = "researcher"  # the researcher's answer to a question, kept to be quoted
MESSAGE = "message"  # evidence that quotes what the researcher wrote in a message
MESSAGE_SOURCE = "researcher_message"  # that message, kept as a document to be quoted
#: Where a turn's text goes on after the summary of an unfinished turn (``turns.continuation``):
#: the researcher's words follow it.
NOW_SAYS = "The researcher now says: "


def researcher_words(started: dict[str, Any]) -> str:
    """The researcher's own words that opened a turn (a ``turn.started`` payload): its ``said``,
    never the rest of its text, which may be the platform's (a Run's opening) or the agent's (the
    summary of the turn before). A turn recorded before ``said`` was kept gives the words after
    ``NOW_SAYS``, else none."""
    if "said" in started:
        return str(started["said"] or "")
    text = str(started.get("text") or "")
    return text.split(NOW_SAYS, 1)[1] if NOW_SAYS in text else ""


logger = logging.getLogger(__name__)

#: The first lines of each other sheet ``data_sheets`` gives: enough to tell notes from a table.
SHEET_DOCUMENT_LINES = 60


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


def _text(value: Any) -> str:
    return str(value or "").strip()


#: The question flow of a data Workspace (``ask``): where its agent looks.
DATA_ASK = AskPlan(sources=SOURCES)


def asks_for(app_state, workspace_id: UUID):
    """The check of a question in a data Workspace (``ask.asks_for``)."""
    return ask_flow.asks_for(app_state, workspace_id, DATA_ASK)


STUDY_RECORD = "study_record"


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

    def ref(kind: str, core: str) -> dict[str, Any]:
        from management.workspace.data.store import data_id

        return objects.ref(f"data.{kind}", data_id(core, context.workspace_id, floor), 1)

    async def note(kind: str, summary: str, **payload: Any) -> None:
        async with study_writes(context.app_state, context.workspace_id) as db:
            await append_record(
                db,
                context.workspace_id,
                kind=kind,
                payload={"summary": summary, **payload},
                actor_kind="agent",
                actor_user_id=context.user_id,
                actor_label=f"{context.role}:{context.model}",
            )

    # ---- findings ---------------------------------------------------------------------------

    async def outcome_unsettled(_params: Any) -> bool:
        """Whether that there is no outcome is still to be said: asked once."""
        return not await run(lambda r: service.cleaning(r).declared())

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["added", "runs", "looks", "refused", "why_refused"],
        title="Add findings",
    )
    async def data_add_finding(items: list[FindingItem]) -> Result:
        """Add findings of yours, many in one call, each backed by evidence on this data version:
        run ids of your code (that ended ok) or ids of findings of the library. Write only numbers
        they give. A finding is what no finding of the library reports: rows or values a check
        already reports (your run counts them again, on fewer columns or under another name) are
        that finding's, classified with data_classify_finding citing your run, never a second
        line of the label. An item that is refused is refused alone, with why; put every finding
        you have ready in one call."""
        added: list[Any] = []
        refused: list[str] = []
        for item in items:
            try:
                try:
                    statistics = json.loads(item.statistics_json or "{}")
                except ValueError as error:
                    raise Refused("statistics_json is not JSON") from error
                made = await run(
                    lambda r, item=item, statistics=statistics: service.cleaning(r).add_finding(
                        name=item.name,
                        kind=item.kind,
                        columns=item.columns,
                        evidence_id=[core_id(e) for e in item.evidence],
                        statistics=statistics if isinstance(statistics, dict) else {},
                        reason=item.reason,
                        covers=item.covers,
                    )
                )
                added.append(made)
            except Refused as error:
                refused.append(f"{item.name}: {error.reason}")
        if not added:
            raise Refused("; ".join(refused) or "give at least one finding")
        data: dict[str, Any] = {
            "added": {"n": len(added)},
            "runs": {"n": added[-1].attempts["runs"]},
            "looks": {"n": added[-1].attempts["looks"]},
        }
        if refused:
            data |= {"refused": {"n": len(refused)}, "why_refused": refused}
        return Result(data, refs=[ref("finding", made.id) for made in added], words=refused)

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["rejected", "runs", "looks"],
        title="Dismiss a finding",
    )
    async def data_reject_finding(finding_id: str, evidence: list[str], reason: str) -> Result:
        """Reject a finding of the library with evidence on this data version (run ids, or ids
        of findings of the library); written at once, the researcher can restore it."""
        made = await run(
            lambda r: service.cleaning(r).reject_finding(
                core_id(finding_id),
                [core_id(e) for e in evidence],
                reason,
                by,
                check_numbers=True,
            )
        )
        return Result(
            {"rejected": {"n": 1}, "runs": {"n": made.attempts["runs"]},
             "looks": {"n": made.attempts["looks"]}},
            refs=[ref("finding", made.id)],
        )  # fmt: skip

    # ---- the dictionary ---------------------------------------------------------------------

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["columns"],
        title="Read the columns of the data",
    )
    async def data_columns(levels: int = 20, rows: int = 5) -> Result:
        """Every column of the data: its stored type, suggested and confirmed role, distinct and
        missing counts, value labels and declared missing values, its meaning if one is written,
        its ``levels`` most common values with their counts and, for numbers, min, quartiles and
        max; then ``rows`` rows of the table. Read it first when you describe the columns or
        need their values; a declared outcome shows its name and meaning only. Where the data's
        classification keeps it from you, it gives each column's counts only."""
        if context.scope != OPEN:
            made = await run(lambda r: service.columns_view(r, 0, 0))
            counts = {
                c["name"]: {
                    "n": made["n_rows"],
                    **{k: c[k] for k in ("missing", "distinct") if c.get(k) is not None},
                }
                for c in made["columns"]
            }
            return Result({"columns": counts}, words=list(counts))
        made = await run(lambda r: service.columns_view(r, max(0, levels), max(0, rows)))
        return Result(made, rows=len(made["sample"]))

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        name=STUDY_RECORD,
        title="Read what was decided so far",
    )
    async def study_record() -> Result:
        """What was decided so far, written by code from the Study Record: the data version, the
        purpose, the outcome, the seal (method and part), the source documents, the context of
        the data, the timing answers, the researcher's own answers, what each change of phase
        left open or carried, the state of the independent critique, the number of the latest
        Working Revision and whether a version of this recipe is published. Read it before you
        sum up a phase or when you need an earlier decision, in place of searching for it: it is
        open in every phase."""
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
        words=[
            "layers",
            "charts",
            "more",
            "layer",
            "state",
            "reason",
            "kind",
            "title",
            "columns",
            "n",
            "part",
            "based_on",
            "explanation",
            "see",
            "why",
            "detail",
            "summary",
            "held_back",
        ],
        title="Read the EDA of the data",
    )
    async def data_eda(layer: str = "") -> Result:
        """What the EDA engine found on the latest data version, in its layers (structure,
        columns, quality, relations, multivariate, time and groups; the outcome's chart opens
        with ``data_outcome_chart``): each chart with what it shows, why it matters and the
        detail, its columns, its n and the part of the rows it read, the findings it rests on
        and, where the data's classification lets you see them, the summary numbers it draws.
        Read it whenever you reason about the data: it is open in every phase. ``layer``: only
        the charts of one layer, by the name it has here. When writing an EDA summary, lead with
        up to 3 observations, state their row scope, and do not infer causation from association.
        Keep the evidence and uncertainty."""
        story = await run(service.eda)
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
                                             "based_on", "explanation", "held_back")},
                        "summary": ((c.get("spec") or {}).get("data") or {}).get("values"),
                    }
                    for c in charts
                ],
            }
        )  # fmt: skip

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["sourced", "unsourced", "refused"],
        title="Propose what the columns mean",
    )
    async def data_propose_meaning(items: list[MeaningItem]) -> Result:
        """Propose what several columns mean in one call: each item a column, its meaning, unit
        and role, quoting a source document word for word (``document`` is its sha256). When the
        researcher stated the meaning in a message, ``document`` is ``message`` and ``quote``
        their words exactly: the message is kept as a source document. Each item is checked on
        its own: a quote not found leaves that column unsourced, an item that is wrong (no such
        column or document, a message that does not hold the quote) is refused, and neither
        touches the others."""
        if not items:
            raise Refused("give at least one item")
        documents = [item.document for item in items]  # a quoted message becomes its sha256
        unquoted: dict[int, str] = {}  # a message that does not hold the quote: why
        for i, item in enumerate(items):
            if item.document == MESSAGE:
                try:
                    documents[i] = (await quoted({"ref": MESSAGE, "quote": item.quote}))["ref"]
                except Refused as error:
                    unquoted[i] = str(error)

        def propose_all(r) -> list[tuple[str, Any]]:
            work = service.cleaning(r)
            out: list[tuple[str, Any]] = []
            for i, item in enumerate(items):
                if i in unquoted:
                    out.append((item.column, unquoted[i]))
                    continue
                try:
                    out.append((item.column, propose_meaning(
                        work, column=item.column, meaning=item.meaning, role=item.role, by=by,
                        unit=item.unit or None, document_sha256=documents[i] or None,
                        quote=item.quote or None,
                    )))  # fmt: skip
                except CleaningError as error:
                    out.append((item.column, str(error)))
            return out

        made = await run(propose_all)
        counts: dict[str, Any] = {}
        refused: list[str] = []
        for column, got in made:
            if isinstance(got, str):
                refused.append(f"{column}: {got}")
                state = "refused"
            else:
                state = "sourced" if got.sourced else "unsourced"
            counts.setdefault(state, {"n": 0})["n"] += 1
        if refused:
            counts["why_refused"] = refused
        return Result(
            counts,
            refs=[ref("columnmeaning", got.id) for _, got in made if not isinstance(got, str)],
            words=["why_refused", *refused],
        )

    async def evidenced(evidence_json: str) -> list[dict[str, Any]]:
        """The evidence of something the agent settles: a JSON list of items with a ``ref`` (a
        finding id, ``column:<name>``, a document's sha256 with a word-for-word ``quote``, or
        ``answer:<call_id>`` of the researcher's answer, or ``message`` with a ``quote`` of what
        the researcher wrote in a message, word for word). What it cites must exist, and a quote
        must be in its document: a quoted message is kept as a document and cited by its
        sha256 like one."""
        try:
            items = json.loads(evidence_json or "[]")
        except ValueError as error:
            raise Refused("evidence_json is JSON") from error
        if (
            not isinstance(items, list)
            or not items
            or not all(isinstance(i, dict) and _text(i.get("ref")) for i in items)
        ):
            raise Refused("settling needs evidence: a JSON list of objects, each with a ref")
        kept = []
        for item in items:
            target = str(item["ref"])
            if target.startswith("answer:"):
                await answer_text(target.removeprefix("answer:"))
            elif target == MESSAGE:
                item = await quoted(item)
            else:
                cited = {**item, "ref": core_id(target)}
                held = await run(lambda r, cited=cited: resolve(r, cited))
                if "quote" in item and held.get("quote") != item["quote"]:
                    item = {k: v for k, v in item.items() if k != "quote"}  # no document's words
            kept.append(item)
        return kept

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["classified", "refused", "why_refused", "error", "signal", "unknown"],
        title="Classify the findings",
    )
    async def data_classify_finding(items: list[ClassifyItem]) -> Result:
        """Classify findings of the checks yourself, many in one call, each from its evidence: error
        (the data is wrong here, or right but in a form an analysis would misread, such as a code
        among numbers: a step must answer it; the finding's own measure may be its evidence), signal
        (it is real and usable as it is: the values you looked at are what the column's meaning
        allows and show no sign of an error, even when no document vouches for them; so a signal,
        like an unknown, cites a run of yours on the rows, a quote of the source or the researcher's
        answer: calling an alarm real is a reading of the rows; a text with no sign of an order or a
        structure is a plain category; a value that is only rare, large or far from the others, with
        nothing that shows an error, is a signal: say what you assume and what would change it),
        unknown (what you looked at points both ways: a sign of an error you can name and a sign of
        a real value alike, never only that an error cannot be ruled out; it stays, goes into the
        multiverse and the limitations; so an unknown cites a run of yours on the rows or a quote of
        the source, not the finding alone, and a silent source is no reason for it). Evidence as for
        data_confirm_role: a finding id, column:<name>, a document's sha256 with a word-for-word
        quote, a run id of yours, answer:<call_id> of the researcher, or "message" with a "quote" of
        what the researcher wrote, word for word. An item without evidence or reason is refused
        alone. Findings that one reason and one evidence decide alike (the same kind and reading on
        several columns) go in one item: the first as finding_id, the others in ``also``; write each
        its own item when the reason differs. The researcher may correct any; you never need their
        confirmation for a technical classification."""
        if not items:
            raise Refused("give at least one item")
        checked: list[tuple[ClassifyItem, list[dict[str, Any]] | str]] = []
        for item in items:
            try:
                evidence: list[dict[str, Any]] | str = await evidenced(item.evidence_json)
                if item.status in ("unknown", "signal") and not _looked(evidence):
                    raise Refused(
                        f"a{'n' if item.status == 'unknown' else ''} {item.status} cites what you "
                        "looked at: a run of yours on these rows, a quote of the source or the "
                        "researcher's answer; the finding alone is not that"
                    )
            except Refused as refused:
                evidence = refused.reason
            for finding_id in dict.fromkeys([item.finding_id, *item.also]):
                one = item.model_copy(update={"finding_id": finding_id, "also": []})
                checked.append((one, evidence))

        def classify_all(r) -> list[tuple[ClassifyItem, Any]]:
            out: list[tuple[ClassifyItem, Any]] = []
            for item, evidence in checked:
                if isinstance(evidence, str):
                    out.append((item, evidence))
                    continue
                try:
                    grade = _graded(service.cleaning(r), evidence)
                    reason = f"{grade}: {item.reason}" if item.status == "error" else item.reason
                    made = service.classify(r, item.finding_id, item.status, reason, by)
                    out.append((item, (made, evidence)))
                except KNOWN as error:
                    out.append((item, str(error)))
            return out

        done = await run(classify_all)
        refused = [f"{item.finding_id}: {got}" for item, got in done if isinstance(got, str)]
        counts: dict[str, Any] = {"classified": {"n": len(done) - len(refused)}}
        for item, got in done:
            if isinstance(got, str):
                continue
            made, evidence = got
            counts.setdefault(item.status, {"n": 0})["n"] += 1
            await note(
                "finding.classified",
                f"The agent classified {made['kind']}: {item.status}; you may change it.",
                finding=made["id"], status=item.status, evidence=evidence, reason=item.reason,
                by=by,
            )  # fmt: skip
        if refused:
            counts["refused"] = {"n": len(refused)}
            counts["why_refused"] = refused
        return Result(
            counts,
            refs=[ref("finding", got[0]["id"]) for _, got in done if not isinstance(got, str)],
            words=refused,
        )

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["settled"],
        title="Settle what column {column} is used for",
    )
    async def data_confirm_role(column: str, role: str, evidence_json: str, reason: str) -> Result:
        """Settle the role of an important column yourself, with evidence (``evidence_json``: a
        JSON list of {"ref": ...}, a finding id, "column:<name>", a document's sha256 with a
        word-for-word "quote", "answer:<call_id>" of what the researcher told you, or "message"
        with a "quote" of what they wrote in a message, word for word). A role is
        one of: outcome, measure (measured on the unit), unit (names the unit a row belongs to),
        time (when the row was observed: a date, a year, a wave), weight, stratum and cluster
        (the survey's design), identifier (names the row), other. The structural roles set how
        the rows are split and checked, with or without an outcome: the profile and the checks
        run again, and what the old roles made goes stale. Ask them about the context if you need
        it, never "what is the role of this column"; they may correct your choice. When two columns
        each name a case (a patient and their visits), which one must stay independent changes what
        the study is about: ask the researcher (ask_researcher) before you settle the other as
        measure or reject it. Declaring one settles no other. Role outcome declares an outcome, as
        the check's declaration does; a table may have several (heating and cooling): the first is
        the one the cleaning follows, and each is sealed and hidden from code alike. The checks
        that read the outcome wait for the seal decision, so decide it next (data_seal; method none
        reads every row)."""
        evidence = await evidenced(evidence_json)

        def confirm(r) -> tuple[Any, int, list[str]]:
            cleaning = service.cleaning(r)
            before = roles_of(r, cleaning.version.id)
            made = confirm_role(cleaning, column, role, by)
            late = cleaning.declare_outcome(column)[1] if role == "outcome" else []
            stale = service.rerun_after_roles(r, before, force=role == "outcome")
            return made, len(late), stale

        made, late, stale = await run(confirm)
        await service.mark_stale_after_role(
            context.app_state, context.workspace_id, made.model_dump(mode="json"), stale
        )
        await note(
            "role.settled", f"The agent settled role {role} of column {column}; you may change it.",
            column=column, role=role, evidence=evidence, reason=reason, by=by,
        )  # fmt: skip
        if late:
            await note(
                CLAIM_LOWERED,
                f"{late} runs of code read {column} before it was declared the outcome: the "
                "Workspace's claims are exploratory.",
                column=column,
                claim="exploratory",
            )
        return Result({"settled": {"n": 1}}, refs=[ref("columnmeaning", made.id)])

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["settled", "forbidden", "refused", "why_refused"],
        title="Settle when columns are known",
    )
    async def data_settle_timing(items: list[TimingItem]) -> Result:
        """Settle yourself, for several columns in one call, whether each is known before the
        outcome, with evidence (as for data_confirm_role); a column known only after it is
        handed on as a forbidden predictor. Each item is checked on its own. Fill in every column
        of the table before you hand on, and set ``sure`` to false on those nothing gives a time
        for (no document, no plain meaning, no leakage signal): the researcher reads the whole
        table once and corrects it, so do not ask them column by column. When you do ask about the
        context, ask it like this ("when is this value written down: before or after the moment you
        want to predict?"), never "is this column leakage". Say the moment of prediction you assume
        once, not again for every column. When neither they nor the documents say it, decide the
        one the question and the columns best fit and say it in ``reason`` with what would change
        otherwise; ``known_before`` false needs a sign that the value is written after that moment
        (what the column means, a document), never only that its time is not known."""
        if not items:
            raise Refused("give at least one item")
        settled = forbidden = 0
        refused: list[str] = []
        refs = []
        for item in items:
            try:
                evidence = await evidenced(item.evidence_json)
                made = await run(lambda r, i=item: service.answer_timing(
                    r, i.column, i.known_before, i.reason, by, i.sure))  # fmt: skip
            except Refused as error:
                refused.append(f"{item.column}: {error}")
                continue
            await note(
                "timing.settled",
                f"The agent settled: column {item.column} is "
                f"{'known' if item.known_before else 'not known'} before the outcome; you may "
                "change it.",
                column=item.column, known_before=item.known_before, sure=item.sure,
                evidence=evidence,
                reason=item.reason, by=by,
            )  # fmt: skip
            settled += 1
            forbidden += made["constraint"] is not None
            refs.append(ref("timinganswer", made["answer"]["id"]))
        counts: dict[str, Any] = {"settled": {"n": settled}, "forbidden": {"n": forbidden}}
        if refused:
            counts["refused"] = {"n": len(refused)}
            counts["why_refused"] = refused
        return Result(counts, refs=refs, words=refused)

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["settled"],
        title="Settle that each row is one case",
    )
    async def data_declare_one_row_per_case(evidence_json: str, reason: str) -> Result:
        """Settle, with evidence (as for data_confirm_role), that each row is one case and no
        unit repeats: the unit of observation is the row. Use it when no column names a unit;
        a description of a population needs the unit settled one way or the other."""
        evidence = await evidenced(evidence_json)
        made = await run(lambda r: service.one_row_per_case(r, by))
        await note(
            "unit.settled", "The agent settled: each row is one case; you may change it.",
            evidence=evidence, reason=reason, by=by,
        )  # fmt: skip
        return Result({"settled": {"n": 1}}, refs=[ref("constraint", made["id"])])

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["settled"],
        title="Settle that the unit cannot be established",
    )
    async def data_declare_unit_unknown(evidence_json: str, reason: str) -> Result:
        """Settle, with evidence (as for data_confirm_role), that what one row is cannot be
        established: no column names a unit, the sources do not say whether rows repeat a case,
        and the researcher does not know. The understanding goes on; the handoff carries that
        rows may repeat one case and the version cannot confirm. Use it instead of asking again
        when the researcher already said they do not know."""
        evidence = await evidenced(evidence_json)
        made = await run(lambda r: service.unit_unknown(r, reason))
        await note(
            "unit.unknown", "The agent settled: the unit of observation cannot be established; "
            "you may change it.", evidence=evidence, reason=reason, by=by,
        )  # fmt: skip
        return Result({"settled": {"n": 1}}, refs=[ref("limitation", made["id"])])

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["settled"],
        title="Settle that the rows are in time order",
    )
    async def data_declare_time_order(evidence_json: str, reason: str) -> Result:
        """Settle, with evidence (a document that says the rows are ordered by date, or a column
        of times), that the rows are in time order: the handoff then says to keep the order and
        validate on later rows only. Read it from the sources: a document often says it."""
        evidence = await evidenced(evidence_json)
        made = await run(lambda r: service.time_order(r, reason, by, evidence))
        await note(
            "order.settled", "The agent settled: the rows are in time order; you may change it.",
            evidence=evidence, reason=reason, by=by,
        )  # fmt: skip
        return Result({"settled": {"n": 1}}, refs=[ref("constraint", made["id"])])

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["settled"],
        title="Settle how the outcome is scored",
    )
    async def data_settle_metric(metric: str, baseline: str, reason: str) -> Result:
        """Settle how a class outcome is to be scored by the stages after, and against which
        baseline, from the shares of its classes (the work of the Explore phase says how rare the
        rarest is) and the researcher's purpose; ``reason``: why this metric fits those shares
        and that purpose. It goes to the handoff and on the label."""
        made = await run(lambda r: service.settle_metric(r, metric, baseline, reason, by))
        await note(
            "metric.settled", f"The agent settled the score: {metric}, against {baseline}; you "
            "may change it.", metric=metric, baseline=baseline, reason=reason, by=by,
        )  # fmt: skip
        return Result({"settled": {"n": 1}}, refs=[ref("limitation", made["id"])])

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=True,
        words=["declared"],
        title="Declare the positive class {level}",
    )
    async def data_declare_positive_class(level: str) -> Result:
        """The outcome's level counted as positive (the event the study is about, such as a
        subscription or a malignant tumour), as the documents or the researcher name it, written
        as the table writes it now (a later change of codes carries it along): ask the
        researcher when no document says (ask_researcher). Never read the outcome to find it.
        Every handoff names it, so design knows what a rate or a recall counts."""
        made = await run(lambda r: service.cleaning(r).declare_positive(level))
        return Result({"declared": {"n": 1}}, refs=[ref("constraint", made.id)], words=[level])

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=True,
        words=["declared"],
        title="Declare that the data has no outcome yet",
        waits=outcome_unsettled,
    )
    async def data_declare_no_outcome() -> Result:
        """Once the researcher says the data has no outcome (yet): code may then run on every
        column. Declaring an outcome later turns every run before into a look at it."""
        made = await run(lambda r: service.cleaning(r).declare_no_outcome())
        return Result({"declared": {"n": 1}}, refs=[ref("constraint", made.id)])

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["documents"],
        title="Read the list of source documents",
    )
    async def data_documents() -> Result:
        """The source documents of the dictionary: name and sha256 (quote them by sha256). Read
        them (data_search_document, data_read_document) and keep what they say with
        data_extract_from_document before you propose meanings or ask what they answer. When
        there is none, ask the researcher once (ask_researcher) whether they have
        a file that describes the data, which they can upload; then go on either way. When the
        researcher states what a code or a column means in a message, record it with
        data_propose_meaning (document ``message``, their words as the quote) before proposing a
        step that relies on it; never ask them to upload what they already wrote."""
        docs = await run(lambda r: [d for d in r.items(Document)])
        group = {d.sha256: {"n": len(d.text), "label": d.name} for d in docs}
        return Result(
            {"documents": group},
            words=[*group, *(d.name for d in docs)],
        )

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["text", "start", "end", "total", "withheld"],
        title="Read a source document from {start}",
    )
    async def data_read_document(sha256: str, start: int = 0, length: int = 0) -> Result:
        """The text of a source document from character ``start`` (``end`` says where to go on,
        ``total`` how long it is; length 0 reads as much as one call gives). A line that holds a
        row of the data is withheld."""
        got = await run(lambda r: service.read_document(r, sha256, start, length))
        position = {k: str(got[k]) for k in ("start", "end", "total")}
        return Result(
            {"text": got["text"], **position, "withheld": {"n": got["withheld"]}},
            words=[got["text"], *position.values()],
        )

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["matches", "passages", "withheld"],
        title="Search a source document for {query}",
    )
    async def data_search_document(sha256: str, query: str) -> Result:
        """The passages of a source document around a phrase, each under its position (read
        more there with data_read_document). A line that holds a row of the data is withheld."""
        got = await run(lambda r: service.find_in_document(r, sha256, query))
        group = {str(at): {"n": len(text), "label": text} for at, text in got["passages"]}
        return Result(
            {"matches": {"n": got["matches"]}, "passages": group,
             "withheld": {"n": got["withheld"]}},
            words=[*group, *(cell["label"] for cell in group.values())],
        )  # fmt: skip

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["extracted", "sourced", "findings", "refused", "why_refused"],
        title="Record what the document says",
    )
    async def data_extract_from_document(items: list[ExtractItem]) -> Result:
        """Keep what source documents say, many things in one call, each quoting its document
        (``sha256``) word for word: an item whose quote is not in the document is refused, and
        no item touches the others. column_meaning (with columns and role, unit if it has one)
        goes into the column dictionary as sourced. code (with the column and the value, such as
        -1) says what a special value stands for and attaches to its finding: classify with it.
        timing says when a column is known (settle it yourself, and ask the researcher only when
        the documents leave it open). sampling and collection go into the data context. Read the
        whole document first, then keep everything it says in one call."""
        if not items:
            raise Refused("give at least one item")

        def extract_all(r) -> list[tuple[ExtractItem, Any]]:
            out: list[tuple[ExtractItem, Any]] = []
            for item in items:
                try:
                    out.append((item, service.extract_from_document(
                        r, by, document_sha256=item.sha256, kind=item.kind,
                        content=item.content, quote=item.quote, columns=item.columns,
                        role=item.role or None, unit=item.unit or None, code=item.code or None,
                    )))  # fmt: skip
                except KNOWN as error:
                    out.append((item, str(error)))
            return out

        made = await run(extract_all)
        refused = [
            f"{item.kind} {item.columns}: {got}" for item, got in made if isinstance(got, str)
        ]
        kept = [got for _, got in made if not isinstance(got, str)]
        for got in kept:
            if got["context"] is not None:
                await service.mark_stale_after_context(
                    context.app_state,
                    context.workspace_id,
                    got["context"]["context"],
                    got["context"]["replaced"],
                )
        counts: dict[str, Any] = {
            "extracted": {"n": len(kept)},
            "sourced": {"n": sum(got["sourced"] for got in kept)},
            "findings": {"n": sum(len(got["findings"]) for got in kept)},
        }
        if refused:
            counts["refused"] = {"n": len(refused)}
            counts["why_refused"] = refused
        return Result(
            counts,
            refs=[
                ref_
                for got in kept
                for ref_ in (
                    ref("documentextract", got["extract"]["id"]),
                    *(ref("columnmeaning", m) for m in got["meanings"]),
                    *(ref("finding", f) for f in got["findings"]),
                )
            ],
            words=refused,
        )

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
                   reason=reason.strip()[:800], suggestion=suggestion.strip())
        return Result({"next": "End this turn and wait for the researcher's choice."})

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
        kind: Literal["self_answerable", "method", "fact", "value"],
        context: Context,
        options: list[Option],
        explanation: str,
        scope: list[str],
        blocks: list[str],
        detail: str | None = None,
        follows_check: str | None = None,
        picture: Picture | None = None,
        pick: Pick = "one",
    ) -> Result:
        asked = Asked(
            question, kind, context, options, explanation, list(scope), list(blocks), detail,
            follows_check, picture, pick,
        )  # fmt: skip
        made = await ask_flow.ask(context_of_tool, plan, asked)
        return Result(made.data, words=made.words)

    ask_researcher.fn.__doc__ = ASK_DESCRIPTION + EASY
    context_of_tool = context

    from management.workspace.data.critic import ANSWER_CHECK  # it imports this module

    plan = AskPlan(sources=SOURCES, check=ANSWER_CHECK)

    # ---- charts -----------------------------------------------------------------------------

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["recorded", "values"],
        title="Record a chart",
    )
    async def data_add_chart(run_id: str, spec_json: str) -> Result:
        """Record a Vega-Lite 5 chart you built with Altair (``chart.to_dict()``) from the numbers
        of one run of yours (not one that read the outcome). Data inline, fields named as
        summaries (label, count, value...), bars from 0, the subtitle stating n and the rows read,
        usermeta.logos with n and part; every number it draws must be one the run gave."""
        try:
            spec = json.loads(spec_json)
        except ValueError as error:
            raise Refused("spec_json is not JSON") from error
        if not isinstance(spec, dict):
            raise Refused("spec_json is no Vega-Lite object")
        made = await run(lambda r: service.chart(r, core_id(run_id), spec))
        chart = await context.create_object(
            object_kind="data.chart",
            data={"run": ref("run", made["run"])["id"], "spec": made["spec"]},
        )
        return Result(
            {"recorded": {"n": 1}, "values": {"n": made["values"]}},
            refs=[chart, ref("run", made["run"])],
        )

    def mined(made: dict[str, Any]) -> Result:
        """A mining result as cells: each group, rule or component under a label of its own;
        everything else of it stays in the run, for the pattern that names it."""
        method, rows = made["method"], made["rows_used"]
        words: list[str] = []

        def key(where: dict[str, str]) -> str:
            text = " & ".join(f"{c}={v}" for c, v in where.items())
            words.extend([text, *where, *where.values()])
            return text

        run_id = ref("run", made["run"])["id"]
        words.append(run_id)
        out: dict[str, Any] = {"rows": {"n": rows}, "run": {"n": rows, "label": run_id}}
        if method == "clusters":
            out["structure"] = {
                "n": rows, "statistic": made["silhouette"], "p_value": made["null_p"],
                "label": "structure" if made["structure"] else "no structure",
            }  # fmt: skip
            for c in made["clusters"]:
                name = f"cluster {c['cluster']}"
                words.append(name)
                out.setdefault("clusters", {})[name] = {
                    "n": c["rows"], "estimate": c["stability"],
                    "label": "stable" if c["stable"] else "unstable",
                }  # fmt: skip
                out.setdefault("profiles", {})[name] = {
                    col: {"n": c["rows"], "mean": z} for col, z in c["profile"].items()
                }
                words.extend(c["profile"])
        elif method == "components":
            out["retained"] = {"n": made["retained"]}
            for c in made["components"]:
                name = f"component {c['component']}"
                words.append(name)
                out.setdefault("components", {})[name] = {
                    "n": rows, "share": c["variance_share"], "estimate": c["eigenvalue"],
                    "statistic": c["null_95"],
                }  # fmt: skip
                out.setdefault("loadings", {})[name] = {
                    col: {"n": rows, "estimate": v} for col, v in c["loadings"].items()
                }
                words.extend(c["loadings"])
        elif method == "rules":
            out["tested"], out["found"] = {"n": made["tests"]}, {"n": made["found"]}
            out["rules"] = {
                f"{key(r['if'])} -> {key(r['then'])}": {
                    "n": r["rows"], "share": r["support"], "proportion": r["confidence"],
                    "estimate": r["lift"], "p_value": r["p_adjusted"],
                }
                for r in made["rules"]
            }  # fmt: skip
            words.extend(out["rules"])
        else:
            rate = "mean" if made["outcome_kind"] == "numeric" else "rate"
            out["whole"] = {"n": rows, rate: made["whole"]}
            out["tested"], out["found"] = {"n": made["tests"]}, {"n": made["found"]}
            out["subgroups"] = {
                key(g["where"]): {
                    "n": g["rows"], rate: g[rate], "estimate": g["wracc"],
                    "p_value": g["p_adjusted"],
                }
                for g in made["subgroups"]
            }  # fmt: skip
        return Result(out, refs=[ref("run", made["run"])], words=words)

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["rows", "run", "structure", "no structure", "clusters", "profiles", "stable",
               "unstable", "retained", "components", "loadings", "tested", "found", "rules"],
        title="Look for patterns in {columns}",
    )  # fmt: skip
    async def data_mine(
        method: Literal["clusters", "components", "rules"], columns: list[str]
    ) -> Result:
        """Mine the clean version's exploration rows (the outcome never read) with a method of the
        data core, each judged against data that has none. clusters: k-means, k by silhouette,
        tested against one Gaussian cloud of the same covariance and each group's stability under
        resampling (under 0.6 is no real group). components: PCA with Horn's parallel analysis,
        retained = the dimensions beyond chance. rules: rules between levels of two columns
        (numbers in quantile bins), lift with a Fisher test, Benjamini-Hochberg over all. Choose
        the method from the question (read the Skill exploring-and-mining); no structure is a
        result. Record what holds with data_add_pattern(run_id=the run here)."""
        made = await run(lambda r: service.mine(r, method, columns))
        return mined(made)

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["rows", "run", "numbers"],
        title="Check a pattern with the agent's code",
    )
    async def data_check_pattern(
        code: str,
        null: Literal["shuffle_columns", "gaussian"],
        larger: bool = True,
    ) -> Result:
        """Check a pattern found by any method you write (any library of the sandbox): ``code``
        defines ``mine(df)`` returning a dict of the numbers the pattern rests on (a silhouette,
        a lift, a correlation, a share of a group). The platform runs it on the clean version's
        exploration rows (no outcome, at most 2000 rows), on 19 tables with no structure and 20
        bootstrap resamples. Choose the null that removes what your claim says is there:
        shuffle_columns breaks every relation between columns (for associations, rules,
        correlations); gaussian keeps them in one cloud (for groups: shuffling keeps each
        column's own modes). ``larger``: the claim is that the number exceeds chance. Each number
        comes back with its null bar, null_p, bootstrap interval and stability; record what holds
        with data_add_pattern(run_id=the run here)."""
        made = await run(lambda r: service.check_pattern(r, code, null, larger))
        run_id = ref("run", made["run"])["id"]
        numbers = {
            name: {
                "n": made["rows"], "estimate": v["observed"], "mean": v["null_mean"],
                "statistic": v["null_bar"], "p_value": v["null_p"], "ci_low": v["ci_low"],
                "ci_high": v["ci_high"], "share": v["stable"],
            }
            for name, v in made["numbers"].items()
        }  # fmt: skip
        return Result(
            {"run": {"n": made["rows"], "label": run_id}, "numbers": numbers},
            refs=[ref("run", made["run"])],
            words=[run_id, *numbers],
        )

    @tool(
        reads_outcome=True,
        changes_data=False,
        decision=False,
        words=["rows", "run", "whole", "tested", "found", "subgroups"],
        title="Find subgroups by outcome on {columns}",
    )
    async def data_mine_subgroups(columns: list[str]) -> Result:
        """Groups of rows (one condition, or two on different columns) where the outcome differs
        from the rest, on the exploration rows (every row before the seal: a later seal is then
        late): weighted relative accuracy, a test
        each, Benjamini-Hochberg over every group tested; the look counts them all. A subgroup is
        a hypothesis for the next stage, not a finding. Record it with data_add_pattern."""
        # before the seal every row is read: the look says so, and a later seal is late
        made = await run(lambda r: service.mine(r, "subgroups", columns, allow_unsealed=True))
        return mined(made)

    @tool(
        reads_outcome=True,
        changes_data=False,
        decision=False,
        words=["above_noise", "columns"],
        title="Chart the relation with the outcome (after the prediction)",
    )
    async def data_outcome_chart(prediction: str = "", expected: list[str] | None = None) -> Result:
        """The chart of each column's relation with the outcome against the noise bar. When the
        researcher already said what they expect, ``prediction`` is their words, word for word, and
        ``expected`` the columns it names. Do not ask them for one: without it the chart is made
        all the same and labelled "no prediction stated before looking"."""
        if await run(lambda r: service.cleaning(r).outcome) is None:
            raise Refused(
                "no outcome is declared: ask the researcher which column it is (options: the "
                "candidate columns, 'no outcome yet, keep exploring'; the card adds Other), then "
                "settle it with data_confirm_role"
            )
        if prediction.strip() and not await answered(
            context.app_state, context.workspace_id, prediction
        ):
            raise Refused(
                "a prediction is the researcher's answer word for word: ask them "
                "(ask_researcher) and pass it, or leave it out"
            )
        view = await run(
            lambda r: service.outcome(r, list(expected or []), prediction, allow_unsealed=True)
        )
        chart = await context.create_object(
            object_kind="data.chart",
            data={"spec": view["item"]["spec"], "look": view["look"],
                  "prediction": view["prediction"]["id"]},
        )  # fmt: skip
        return Result(
            {"above_noise": {"n": len(view["above_noise"])},
             "columns": {"n": len(view["prediction"]["columns"])}},
            refs=[chart, ref("look", view["look"])],
        )  # fmt: skip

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

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["candidates"],
        title="Search OpenML and UCI for {name}",
    )
    async def data_search(name: str) -> Result:
        """Search OpenML and UCI by name: each candidate's key, rows, columns and licence from the
        catalogues' metadata (key: openml:<id> or uci:<id>)."""
        found = await search(name)
        made = await context.create_object(
            object_kind="data.candidates",
            data={"name": name, "candidates": [c.as_dict() for c in found]},
        )
        group = {
            c.key: {
                "n": c.rows or 0,
                "count": c.columns or 0,
                "label": f"{c.name} v{c.version}" if c.version else c.name,
            }
            for c in found
        }
        words = [*group, *(cell["label"] for cell in group.values())]
        return Result({"candidates": group}, refs=[made], words=words)

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=True,
        words=["chosen"],
        title="Choose a dataset",
    )
    async def data_choose(
        chosen: str, criteria: list[str], scores_json: str, reason: str
    ) -> Result:
        """Record the choice of a dataset: the criteria (variables, sample size, properties,
        licence) and, for every candidate key, a score per criterion (scores_json:
        {"openml:1": {"rows": 1, ...}}). It waits for the researcher."""
        try:
            scores = json.loads(scores_json or "{}")
        except ValueError as error:
            raise Refused("scores_json is not JSON") from error
        if chosen not in scores:
            raise Refused("the chosen dataset needs its scores")
        missing = [k for k, s in scores.items() if set(criteria) - set(s)]
        if missing:
            raise Refused(f"every criterion needs a score, for {missing[0]}")
        async with study_reads(context.app_state, context.workspace_id) as db:
            rows = await db.scalars(
                select(StudyRecord)
                .where(
                    StudyRecord.workspace_id == context.workspace_id,
                    StudyRecord.seq > await data_floor(db, context.workspace_id),
                    StudyRecord.object_kind == "data.candidates",
                )
                .order_by(StudyRecord.seq.asc())
            )
            known = {
                c["key"]: c
                for row in rows
                for c in ((row.payload or {}).get("data") or {}).get("candidates", [])
            }
        absent = [k for k in scores if k not in known]
        if absent:
            raise Refused(f"{absent[0]} is no candidate of a search of this Workspace")
        made = await context.create_object(
            object_kind="data.choice",
            data={
                "chosen": chosen,
                "criteria": criteria,
                "scores": scores,
                "candidates": [known[k] for k in scores],
                "reason": reason,
            },
        )
        return Result({"chosen": {"n": 1}}, refs=[made])

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["sheets"],
        title="List the sheets of the workbook",
    )
    async def data_sheets() -> Result:
        """The tables of the original this Workspace was opened from: for a workbook, one per
        sheet that reads as a table (its name, rows, columns, version id), and which one is open.
        No sheet is joined to another. ``documents`` holds the text of every other sheet, its
        first lines: read a codebook or notes sheet there as a document of the original, not as a
        table. When another sheet looks like the study's main table, say why to the researcher,
        who opens a Workspace on it."""
        async with study_reads(context.app_state, context.workspace_id) as db:
            workspace = await db.get(Workspace, context.workspace_id)
            latest = await latest_revision(db, workspace)
            opened = (
                await db.get(PlatformVersion, latest.opened_from_version_id)
                if latest is not None and latest.opened_from_version_id
                else None
            )
            if opened is None or opened.kind != "intake":
                return Result({"sheets": []})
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
        found = {"sheets": sheets, "documents": documents}
        return Result(found, words=["sheets", json.dumps(found)])

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["taken_in", "rows", "findings"],
        title="Download a dataset",
    )
    async def data_intake(key: str, table: str = "") -> Result:
        """Download a dataset (key openml:<id> or uci:<id>) through the Platform's intake, then
        run the checks. When the search found several datasets of that name, or the package holds
        several tables, ask the researcher first with ask_researcher (options: the keys, or the
        table names); it is refused until they answered."""
        from management.workspace import runs

        async with study_reads(context.app_state, context.workspace_id) as db:
            current = await runs.open_run(db, context.workspace_id)
            if current is not None and (current.data.get("plan") or {}).get("fresh_data"):
                raise Refused(
                    "This Run uses its selected dataset; start another Run to use different data."
                )
        found, description = await candidate(key)
        others = await search(found.name)
        if fetch.ambiguous(others, found) and not await answered(
            context.app_state, context.workspace_id, key
        ):
            raise Refused(
                "several datasets have this name: ask the researcher which one "
                "(ask_researcher, options: their keys) before taking one in"
            )
        if not found.url:
            raise Refused("the catalogue gives no file for this dataset")
        getter = fetcher()
        try:
            got = await getter.get(found.url)
        except fetch.FetchRefused as error:
            raise Refused(error.reason) from error
        data, filename = got.data, f"{found.name}.csv"
        if found.source == "openml" and urlsplit(got.url).path.lower().endswith(".arff"):
            filename = f"{found.name}.arff"
        tables = fetch.tables_in(data)
        if len(tables) > 1:
            if not table or not await answered(context.app_state, context.workspace_id, table):
                raise Refused(
                    "the package holds several tables: ask the researcher which one "
                    "(ask_researcher, options: the table names) before taking one in"
                )
            if table not in tables:
                raise Refused("no such table in the package")
        if tables:
            chosen = table or tables[0]
            try:
                data = fetch.member(got.data, chosen, getter.max_bytes)
            except fetch.FetchRefused as error:
                raise Refused(error.reason) from error
            filename = chosen.rsplit("/", 1)[-1]
        version_id, data, filename = await _take_in(
            context, found, got, data, filename, chosen_table=table
        )
        page = await fetch.description_page(getter, found)
        checks = await run(
            lambda r: _checked(r, data, filename, str(version_id), found, description, page)
        )
        return Result(
            {"taken_in": {"n": 1}, "rows": {"n": checks["rows"]},
             "findings": {"n": checks["findings"]}},
            refs=[objects.ref("dataset_version", str(version_id), 1)],
        )  # fmt: skip

    # ---- the context of the data and the thresholds ------------------------------------------

    async def answer_text(call_id: str) -> str:
        """The researcher's answer to a question of this Workspace, by its call id."""
        async with study_reads(context.app_state, context.workspace_id) as db:
            rows = await db.scalars(
                select(StudyRecord).where(
                    StudyRecord.workspace_id == context.workspace_id,
                    StudyRecord.seq > await data_floor(db, context.workspace_id),
                    StudyRecord.kind == "approval.decided",
                )
            )
            given = {
                str(p.get("call_id")): str(p["answer"])
                for p in (r.payload or {} for r in rows)
                if p.get("answer")
            }
        if call_id in given:
            return given[call_id]
        held = "; ".join(f"answer:{i} ({text[:60]!r})" for i, text in given.items())
        raise Refused(
            f"no answer of the researcher to {call_id}; their answers here: {held or 'none'}; "
            "to cite what they wrote in a message, "
            'give {"ref": "message", "quote": "<their words, exactly>"}'
        )

    async def quoted(item: dict[str, Any]) -> dict[str, Any]:
        """Evidence that quotes the researcher: the message, or the answer to a question, that
        holds the words, kept as a document and cited by its sha256 with the quote. The words are
        checked one by one; where a line breaks between two of them is no part of what was said."""
        quote = _text(item.get("quote"))
        words = re.compile(r"\s+".join(map(re.escape, quote.split()))) if quote else None
        async with study_reads(context.app_state, context.workspace_id) as db:
            rows = await db.scalars(
                select(StudyRecord)
                .where(
                    StudyRecord.workspace_id == context.workspace_id,
                    StudyRecord.seq > await data_floor(db, context.workspace_id),
                    StudyRecord.kind.in_(("turn.started", "approval.decided")),
                )
                .order_by(StudyRecord.seq.desc())
            )
            said = [
                (f"message {p.get('turn_id')}", researcher_words(p))
                if r.kind == "turn.started"
                else (f"answer {p.get('call_id')}", str(p.get("answer") or ""))
                for r in rows
                if (p := r.payload or {}).get("role") == "assistant"
                # an option they chose is worded by the agent: it is cited by its call id
                and (r.kind == "turn.started" or p.get("response") == "answer")
            ]
        found = next(
            ((name, text, at[0]) for name, text in said if words and (at := words.search(text))),
            None,
        )
        if found is None:
            raise Refused(
                f"the researcher wrote no message or answer with these words: {quote[:200]!r}; "
                "copy their words word for word, or ask them (ask_researcher)"
            )
        name, text, exact = found
        doc = await run(lambda r: add_document(r, f"researcher {name}", text, MESSAGE_SOURCE))
        return {**item, "ref": doc.sha256, "quote": exact}

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["settled", "uncertain"],
        title="Settle the data context: {domain}",
    )
    async def data_settle_context(
        domain: str,
        certainty: str,
        evidence_json: str,
        alternatives_json: str = "[]",
        datasheet_json: str = "{}",
        reason: str = "",
        unknowns_json: str = "[]",
        history: str = "unknown",
        history_evidence_json: str = "[]",
        prior_processing_json: str = "[]",
        understanding_json: str = "[]",
    ) -> Result:
        """Settle the context of the data yourself (no one has to confirm it): the domain, the
        evidence (a JSON list of items, each {"ref": ...}: "column:<name>", a finding id, a
        document's sha256 with a word-for-word "quote", "answer:<call_id>" with a "quote" of
        the researcher's answer to a plain question you asked, or "message" with a "quote" of
        what they wrote in a message), the readings you set aside
        (JSON list of {"reading", "why_not"}), certainty "settled" or "uncertain" (the evidence
        leaves it open, the researcher could not say), and the datasheet (JSON object of
        creator, purpose, funding, unit_of_observation, sampling, collection, time_and_place,
        intended_uses; leave out what nobody knows). unknowns_json: what stays open after you
        searched, each {"what", "implication"}; an uncertain context names one at least.
        history: what was done to the data before it came, apart from how clean it is: "raw"
        only when a document or the researcher says the file is the source as collected
        (history_evidence_json: those items; no trace of processing is not evidence),
        "cleaned" when prior_processing_json names an operation done before it came, each
        {"operation", "evidence": [items]}, else "unknown". understanding_json: your
        understanding of the data, one item per topic (domain, environment, entity,
        observation_unit, data_generation, attribute_semantics, provenance,
        potential_problems), each {"topic", "conclusion", "evidence": [items], "confidence":
        high|medium|low, "unknowns": [...], "implication"}: what you concluded, on what, how
        sure, what stays open, what it means for the analysis. Short of high confidence, name
        the unknowns; a topic nobody can answer is concluded so, on the search you made. Each
        version replaces the last: give every topic you concluded. Read the Skill
        dataset-context first."""
        try:
            evidence = json.loads(evidence_json or "[]")
            alternatives = json.loads(alternatives_json or "[]")
            datasheet = json.loads(datasheet_json or "{}")
            unknowns = json.loads(unknowns_json or "[]")
            said = json.loads(history_evidence_json or "[]")
            prior = json.loads(prior_processing_json or "[]")
            topics = json.loads(understanding_json or "[]")
        except ValueError as error:
            raise Refused(
                "evidence_json, alternatives_json, datasheet_json, unknowns_json, "
                "history_evidence_json, prior_processing_json and understanding_json are JSON"
            ) from error
        lists = (evidence, said, prior, unknowns, topics)
        if not all(isinstance(x, list) and all(isinstance(e, dict) for e in x) for x in lists):
            raise Refused("each JSON list holds objects")
        answers: dict[str, str] = {}

        async def kept_of(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
            out = []
            for item in items:
                target = str(item.get("ref") or "")
                if target.startswith("answer:"):
                    call_id = target.removeprefix("answer:")
                    answers[call_id] = await answer_text(call_id)
                if target == MESSAGE:
                    item = await quoted(item)
                out.append(item)
            return out

        kept = await kept_of(evidence)
        said = await kept_of(said)
        prior = [{**p, "evidence": await kept_of(list(p.get("evidence") or []))} for p in prior]
        topics = [{**t, "evidence": await kept_of(list(t.get("evidence") or []))} for t in topics]

        def settle(r):
            def stored(items):
                out = []
                for item in items:
                    target = str(item.get("ref") or "")
                    if target.startswith("answer:"):
                        call_id = target.removeprefix("answer:")
                        text = answers[call_id]
                        doc = add_document(r, f"researcher answer {call_id}", text, ANSWER_SOURCE)
                        item = {**item, "ref": doc.sha256}
                    out.append(item)
                return out

            return service.settle_data_context(
                r, by, domain=domain, certainty=certainty, evidence=stored(kept),
                alternatives=alternatives if isinstance(alternatives, list) else [],
                datasheet=datasheet if isinstance(datasheet, dict) else {},
                reason=reason or None, unknowns=unknowns, history=history,
                history_evidence=stored(said),
                prior_processing=[{**p, "evidence": stored(p["evidence"])} for p in prior],
                understanding=[{**t, "evidence": stored(t["evidence"])} for t in topics],
            )  # fmt: skip

        made = await run(settle)
        await service.mark_stale_after_context(
            context.app_state, context.workspace_id, made["context"], made["replaced"]
        )
        state = made["context"]["certainty"]
        return Result({state: {"n": 1}}, refs=[ref("datacontext", made["context"]["id"])])

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["added", "refused", "why_refused", "labels"],
        title="Check the valid ranges of columns",
    )
    async def data_add_range_check(items: list[RangeItem]) -> Result:
        """Record what your own code found outside a valid range of several columns in one call
        (an age of 0 to 120, a count never below 0), each range set from the settled context,
        never from a list. Run the checks in the sandbox first and print the bounds you used and
        the counts: each item's ``evidence`` is that run's id. ``source_json`` says where the
        range comes from: {"kind": "document", "ref": <sha256>, "quote": <word for word>},
        {"kind": "context", "ref": <context id>} or {"kind": "reasoning", "said": <your
        reasoning>}. A range without a source is refused; each item is checked on its own.
        On the outcome it is a look at the outcome, recorded as one: before some rows are kept
        aside, do it only when the study needs it.
        Nothing is changed in the data; each finding keeps its readings open. With no value
        outside the range, the finding is "clear": the check passed, nothing to classify."""
        if not items:
            raise Refused("give at least one item")
        added, labels, refused, refs = 0, [], [], []
        for item in items:
            try:
                source = json.loads(item.source_json or "{}")
                counts = json.loads(item.counts_json or "{}")
            except ValueError:
                refused.append(f"{item.column}: source_json and counts_json are JSON")
                continue
            if not isinstance(source, dict):
                refused.append(f"{item.column}: source_json is an object with a kind")
                continue
            if isinstance(source.get("ref"), str):
                source = {**source, "ref": core_id(source["ref"])}
            try:
                made = await run(
                    lambda r, i=item, s=source, c=counts: add_range_check(
                        service.cleaning(r), column=i.column, low=i.low, high=i.high, source=s,
                        evidence=[core_id(e) for e in i.evidence], reason=i.reason,
                        counts=c if isinstance(c, dict) else {},
                    )
                )  # fmt: skip
            except Refused as error:
                refused.append(f"{item.column}: {error}")
                continue
            added += 1
            labels.append(made.kind)  # "clear": nothing outside the range, nothing to classify
            refs.append(ref("finding", made.id))
        counts_out: dict[str, Any] = {"added": {"n": added}}
        if labels:
            counts_out["labels"] = sorted(set(labels))
        if refused:
            counts_out["refused"] = {"n": len(refused)}
            counts_out["why_refused"] = refused
        return Result(counts_out, refs=refs, words=[*labels, *refused])

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=True,
        words=["changed", "stale"],
        title="Change a limit of the checks to {value}",
    )
    async def data_propose_params(field: str, value: str, reason: str) -> Result:
        """Propose a change of one threshold of this Workspace (a field of Params; ``value`` as
        JSON, e.g. 10 or 0.05), with why. It waits for the researcher; approved, it is written to
        the Study Record and what the old threshold made goes stale. The bounds of the integrity
        rules (min_cell, the false discovery rate of a correction) cannot be crossed."""
        try:
            parsed = json.loads(value)
        except ValueError:
            parsed = value
        who = f"{reviewer} (proposed by {by})"
        made = await run(lambda r: service.change_param(r, field, parsed, reason, who))
        stale = await service.mark_stale_after_params(
            context.app_state, context.workspace_id, made["change"], made["computed"]
        )
        return Result(
            {"changed": {"n": 1}, "stale": {"n": stale}},
            refs=[ref("paramschange", made["change"]["id"])],
        )

    # ---- verify and handoff ----------------------------------------------------------------

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        words=["critique"],
        title="Wait for the independent critique",
    )
    async def data_wait_for_critique(seconds: int = 240) -> Result:
        """Wait for the independent critique the verification started (at most ``seconds``, up
        to 600), then its state: done, running, failed, unavailable, stale or not_independent.
        Call it in the Verify phase, when the critique is all it still needs; while it runs, and
        in every earlier phase, go on with the work. A failed one starts again with
        ``data_verify``; one that failed again is ``unavailable``: go on, the label carries it.
        Weigh an objection to a step the researcher chose against what you measured. One that brings
        no measurement against it (no document confirms the step) is a limitation to record, not
        a question to ask again. One that does is theirs to decide: tell them what each
        measurement shows (ask_researcher), recommend what they support, and do not withdraw the
        step yourself. When it asks for a source, record one (data_propose_meaning)."""
        from management.workspace.data import critic  # it imports this module

        task = await critic.critics_of(context.app_state).task_for(
            context.app_state, context.workspace_id
        )
        if task is not None:
            try:
                await asyncio.wait_for(asyncio.shield(task), timeout=max(1, min(seconds, 600)))
            except Exception:  # noqa: BLE001 - a timeout or its failure: the state says which
                pass
        _, state = await phase_inputs(context.app_state, context.workspace_id)
        state = state or "not_run"
        return Result({"critique": state}, words=["critique", state])

    async def handed_off(arguments) -> str | None:
        """Why this revision needs no handoff, told before the researcher is asked for one: a live
        one approved the same published revision twice."""
        revision = arguments.get("revision")
        async with context.app_state.session_factory() as db:
            workspace = await db.get(Workspace, context.workspace_id)
            latest = await latest_revision(db, workspace)
            if latest is not None and latest.number != revision:
                return f"revision {revision} is not the latest ({latest.number}): ask again for it"
            if await published_from_recipe(db, workspace, revision):
                return (
                    f"revision {revision} is already published: a request that changed no step "
                    "needs no new version, answer it (answer_request)"
                )
        return None

    async def needs_the_researcher(arguments: dict[str, Any]) -> bool:
        """The first version waits for the researcher. A correction of it does not when they
        approved every step it adds: they agreed to it there, for the whole study."""
        async with context.app_state.session_factory() as db:
            workspace = await db.get(Workspace, context.workspace_id)
            return not await corrected_by_the_researcher(
                db, workspace, (arguments or {}).get("revision")
            )

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=True,
        refuses=handed_off,
        waits=needs_the_researcher,
        words=["published"],
        title="Pass the prepared data to the next step",
    )
    async def data_request_handoff(revision: int, summary: str) -> Result:
        """Ask the researcher to hand off Working Revision ``revision`` (its number is in
        ``study_record``), the version the next stages build on, once Verify is done and the
        report is written (``data_write_report``).
        ``summary``: what the researcher needs to decide: what you checked in
        each column and found there ("nothing wrong" too), what you repaired, what you left as it
        is and why, and what they asked for that could not be done. An open question that is no
        error does not make the table unclean: say what it is and what it means for their use.
        They read it on the card. A correction of a version already handed on, whose every new
        step they approved, goes on without a second card. A revision that is no longer the latest
        is refused. On
        approval the platform publishes it as the researcher does (its integrity checked again,
        every limitation on its label); an integrity error refuses it with its codes. Once it is
        published the handoff is done: end the turn with a short summary of what was published
        and its limits, from this result, without reading the record again."""
        from management.core.errors import APIError
        from management.workspace.data.lifecycle_routes import (
            PublishBlocked,
            publish_revision_as,
        )

        if why := await handed_off({"revision": revision}):
            raise Refused(why)
        async with context.app_state.session_factory() as db:
            workspace = await db.get(Workspace, context.workspace_id)
            latest = await latest_revision(db, workspace)
            if latest is None:
                raise Refused("no Working Revision to publish yet")
            if latest.number != revision:
                raise Refused(
                    f"revision {revision} is not the latest ({latest.number}): ask again for it"
                )
            # the researcher who approved the card is the publisher
            principal = Principal(
                user=await db.get(User, context.user_id), session=None, raw_secret=""
            )
            try:
                version = await publish_revision_as(
                    context.app_state, db, principal, context.study_id,
                    context.workspace_id, revision, "", None,
                )  # fmt: skip
            except PublishBlocked as blocked:
                raise Refused(str(blocked)) from blocked
            except APIError as error:
                raise Refused(error.message) from error
        # what the summary rests on: the label and the limits the version carries
        quality = version.quality_label or {}
        label = str(quality.get("text") or "")
        limits = "; ".join(str(x.get("text")) for x in quality.get("limitations") or [])
        return Result(
            {"label": label, "limitations": limits},
            words=["label", "limitations", label, limits],
            refs=[objects.ref("dataset_version", str(version.id), None)],
        )

    # ---- the report ---------------------------------------------------------------------------

    async def overview() -> dict[str, Any]:
        from management.workspace.data.reading import gathered

        async with context.app_state.session_factory() as db:
            workspace = await db.get(Workspace, context.workspace_id)
        found = await gathered(context.app_state, workspace, actor)
        if not found:
            raise Refused("no data version is read yet: there is nothing to report")
        return found["overview"]

    # ---- the phases -------------------------------------------------------------------------

    return [
        *report.tools("data", overview, context, report.SECTIONS),
        data_add_finding,
        data_reject_finding,
        data_settle_context,
        data_add_range_check,
        data_propose_params,
        data_columns,
        data_eda,
        study_record,
        data_wait_for_critique,
        data_request_handoff,
        data_propose_meaning,
        data_classify_finding,
        data_confirm_role,
        data_declare_no_outcome,
        data_declare_positive_class,
        data_declare_one_row_per_case,
        data_declare_unit_unknown,
        data_declare_time_order,
        data_settle_metric,
        data_settle_timing,
        data_documents,
        data_read_document,
        data_search_document,
        data_extract_from_document,
        ask_researcher,
        data_review_goal,
        data_add_chart,
        data_outcome_chart,
        data_mine,
        data_mine_subgroups,
        data_check_pattern,
        data_search,
        data_choose,
        data_intake,
    ]


async def phase_inputs(app_state, workspace_id: UUID) -> tuple[bool, str | None]:
    """What the phases need beside the core record: whether a version published from the
    Workspace's recipe is active, and the state of the independent critique."""
    from management.workspace.data import critic  # it imports this module

    async with study_reads(app_state, workspace_id) as db:
        workspace = await db.get(Workspace, workspace_id)
        published = await published_from_recipe(db, workspace)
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


#: What the model is told when it answered before the handoff with nothing waiting
#: for the researcher: the researcher handed the walk to it.
GO_ON = (
    "The researcher handed you the whole walk and the study is in {phase}, before the "
    "handoff. Do not end the turn: go on with the next open item of this phase (your "
    "instructions list them) or propose the next phase. End it only to wait for the researcher "
    "or once publication is requested."
)
#: What the model is told when it answered in the handoff phase and nothing is
#: published: a refusal it read is work left, not the end of the walk.
HANDOFF_ON = (
    "The study is at the handoff and no version is published yet. Do not end the "
    "turn: repair what refused the handoff, record each finding you rechecked with "
    "record_finding_recheck, ask the researcher with ask_researcher what only they hold (a fact "
    "about a column, a choice), then request the handoff again."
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


#: What the model is told, once per set of blockers, when it answered in the handoff while
#: confirmed critique blockers stop publication: to clear what the record already shows instead of
#: handing the researcher a change no tool or screen of theirs makes, which loops the run.
BLOCKERS_OPEN = (
    "Publication is blocked by open critique findings: {listed}. Do not end the turn by asking "
    "the researcher to record a change in the workspace: they have no screen for it. For each "
    "finding, check the evidence yourself (study_record, the handoff constraints: a column of "
    "role identifier or unit is already handed on as a forbidden predictor). When it shows the "
    "finding handled, record it as fixed with record_finding_recheck citing that evidence; "
    "repair what a tool of yours can repair and record it. Ask the researcher only for a choice "
    "or a fact they hold. If nothing can clear a finding, say which one and why, then end."
)


async def _blockers_text(app_state, workspace_id: UUID, actor: Actor) -> tuple[str, str] | None:
    """The open confirmed blockers of the latest critique, listed, with a key of the set; None
    when the version is published or nothing blocks it."""
    from management.workspace.data import critic  # it imports this module

    published, _ = await phase_inputs(app_state, workspace_id)
    if published:
        return None
    purpose = await jobs_of(app_state).run(app_state, workspace_id, service.purpose_of, actor)
    async with study_reads(app_state, workspace_id) as db:
        workspace = await db.get(Workspace, workspace_id)
        review = None if workspace is None else await critic.latest(db, workspace)
    blockers = critic.open_blockers(review, purpose, include_stale=True)
    if not blockers:
        return None
    key = f"{review['object_id']}:{review['version']}:" + ",".join(
        str(b["index"]) for b in blockers
    )
    listed = "; ".join(f"#{b['index']} {str(b['text'])[:240]}" for b in blockers)
    return key, listed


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
    from management.core.errors import APIError
    from management.workspace import exposure
    from management.workspace.configuration import agent_model
    from management.workspace.data.critic import ANSWER_CHECK  # it imports this module
    from management.workspace.turns import WorkspaceContext

    try:
        agent = await agent_model(app_state, workspace.id, Role.ASSISTANT)
        async with study_reads(app_state, workspace.id) as db:
            scope = await exposure.scope_of(db, workspace)
        context = WorkspaceContext(
            app_state=app_state, workspace_id=workspace.id, study_id=workspace.project_id,
            kind=workspace.kind, user_id=user_id, role=str(Role.ASSISTANT), model=agent.name,
            scope=scope,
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
    """The step or feature whose approval the researcher declined is rejected on the record, in
    their name: left proposed, ``hanging_of`` had the agent ask for it again without end."""
    for name, given in calls:
        reason = str(given.get("said") or "the researcher declined it")
        if name == "data_approve_step":
            if given.get("also"):
                continue  # one of several is not theirs to take: which one, the agent asks
            close, of = service.reject, given.get("step_id")
        elif name == "data_approve_feature":
            close, of = service.reject_feature, given.get("feature_id")
        else:
            continue
        with contextlib.suppress(CleaningError):  # decided already, or no such proposal
            await jobs_of(app_state).run(
                app_state,
                workspace_id,
                lambda r, close=close, of=of: close(r, str(of), str(user_id), reason),
                Actor("user", user_id),
            )


def hanging_of(app_state, workspace_id: UUID, actor: Actor, phase=None):
    """What the model is told when it answered and a step or a feature it proposed has no
    request for the researcher: to ask for each now. Before the handoff, to go on (``GO_ON``). In
    the handoff, once per set of open critique blockers, to clear them itself
    (``BLOCKERS_OPEN``); told once, the turn may end on them. With nothing blocking and
    no version published, to go on with the handoff (``HANDOFF_ON``). None when nothing is
    left to do in the turn."""
    told: set[str] = set()

    async def blocked_handoff() -> str | None:
        """The nudge for a new set of blockers, "" for a set already told, None for none."""
        if phase is None:
            return None
        now = phase()
        now = await now if inspect.isawaitable(now) else now
        if now is None or now.key != "handoff":
            return None
        try:
            found = await _blockers_text(app_state, workspace_id, actor)
        except Exception:  # a nudge is advice: never fail the turn over it
            logger.warning("reading the open critique blockers failed", exc_info=True)
            return None
        if found is None:
            return None
        if found[0] in told:
            return ""
        told.add(found[0])
        return BLOCKERS_OPEN.format(listed=found[1])

    async def hanging() -> str | None:
        jobs = jobs_of(app_state)
        steps = await jobs.run(app_state, workspace_id, service.steps, actor)
        try:
            features = await jobs.run(app_state, workspace_id, service.features, actor)
        except CleaningError:
            features = []  # no table is loaded yet: nothing can have been proposed
        proposed = [x["id"] for x in steps if x.get("state") == "proposed"]
        theirs = [
            i for i in proposed
            if await jobs.run(
                app_state, workspace_id, lambda r, i=i: service.researcher_approves(r, i), actor
            )
        ]  # fmt: skip
        # what waits for the researcher waits on one card
        cards = [i for i in proposed if i not in theirs or len(theirs) == 1]
        asks = [
            *(f"data_approve_step(step_id={i})" for i in cards),
            *(
                [
                    f"data_approve_step(step_id={theirs[0]}, also={theirs[1:]}) (if they declined "
                    "that card, ask which step they would change, reject that one, then ask for "
                    "the rest)"
                ]
                if len(theirs) > 1
                else []
            ),
        ] + [
            f"data_approve_feature(feature_id={x['id']})"
            for x in features
            if x.get("state") == "proposed"
        ]
        if not asks:
            blocked = await blocked_handoff()
            if blocked is not None:
                return blocked or None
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
                return GO_ON.format(phase=now.key)
            if not await _published(app_state, workspace_id):
                return HANDOFF_ON
            return None if await _reported(app_state, workspace_id) else REPORT_ON
        return (
            "You proposed these and did not decide them: "
            + "; ".join(asks)
            + ". Call each now (what is the researcher's to decide waits for them "
            "on a card); do not end the turn before."
        )

    return hanging


def _checked(record, data, filename, version_id, found, description, page) -> dict[str, Any]:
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
