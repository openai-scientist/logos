"""The code that runs before the agent: intent and limits, then the sources. For each source:
its file read and hashed (or, for a file on the researcher's machine, profiled by their runner),
the profile and the five quality dimensions, the candidate keys; for the primary also the data
card draft, the first dictionary, the screening, the anomalies code can find and the recipe hash;
last, the documentation that came with the data. Everything here is code over the tables and the
documents; a model sees nothing yet.

A run with no dataset reads nothing: its ``sources`` item stays red until the agent imports a
public dataset, and ``read_sources`` then reads that one exactly as the prelude reads a source the
run came with."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
from logos_contract import EXTRA_SOURCES_PARAM, PLATFORM_DATASET, ExtraSource, TableCall
from logos_contract.actions import Presence
from logos_contract.artifacts import AccessRecord, Disclosure, Split, Variable
from logos_contract.case import IntentKind
from logos_contract.handoff_decisions import QUESTION_COLUMN
from logos_engine import RunContext, StepError
from logos_engine.harness import Actor, Workspace, load_views, policy_for
from logos_engine.harness.schedule import Unit
from logos_tables.harmonise import is_numeric, level_set
from logos_tables.masks import TOKEN_ANOMALY
from logos_tables.numeric_anomalies import NEAR_COPY_ROWS
from logos_tables.profiling import profile, repeat_gaps, repeated_units
from logos_tables.quality import suppress_counts
from logos_tables.reading import Loaded
from pydantic import ValidationError

from logos_dataset import (
    confirmations,
    documents,
    ledger,
    local,
    population,
    population_ask,
    progress,
    screen,
    table_profile,
    tables,
)
from logos_dataset.anomalies import (
    column_anomalies,
    duplicate_anomalies,
    numeric_anomalies,
    token_anomalies,
)
from logos_dataset.card import build_card, split_of
from logos_dataset.case import earlier_outcome, objective_of, read_case
from logos_dataset.data.sources import Location, Origin, Role, SourceInfo, file_sha256
from logos_dataset.derived import digest, refresh_split
from logos_dataset.jsonsafe import to_jsonable
from logos_dataset.reading import read_dataset
from logos_dataset.sensitive import code_marks
from logos_dataset.words import leave_open_words
from logos_dataset.workspace import (
    LIMIT_FIELDS,
    PRIMARY,
    ZERO_COUNTS,
    anomalies_of,
    is_exploring,
    put,
    put_anomalies,
)

NORMALISATION = "straight quotes, plain spaces, single spacing, no edge whitespace"
#: Why the anomalies of measurement were not looked for in some numeric columns.
_TOO_FEW_ROWS = "too_few_rows"  # they compare at least NEAR_COPY_ROWS rows
_NOT_COMPARED = "past numeric_compare_max"  # only the first columns in file order are compared
DOCUMENTATION = "documentation"  # the role of an extra source that is not a table


@dataclass(frozen=True)
class Planned:
    """A source to read: where it is and what the Platform or the repository says about it."""

    id: str
    role: Role
    filename: str
    licence: str | None
    location: Location
    dataset_version_id: str | None = None
    origin: Origin = "researcher"
    citation: str | None = None
    source_url: str | None = None
    title: str | None = None  # the dataset's name on the data card, when the run names none
    doi: str | None = None


@dataclass
class _Read:
    """One source after reading: the record, the profile and what the card draft needs."""

    info: SourceInfo
    report: dict[str, Any]
    variables: list[Variable]
    raw: pd.DataFrame | None  # None for a file on the researcher's machine
    split: Split | None = None
    disclosure: Disclosure | None = None


def prelude_intent(ctx: RunContext, ws: Workspace) -> None:
    """The case, the outcome the researcher approved earlier for the same question on this file,
    and the thresholds. A check sees no settings, so they go into the workspace."""
    case = read_case(ctx)
    objective = objective_of(case)
    put(
        ws,
        "intent",
        {
            "kind": case.intent.kind.value,
            "exploring": case.intent.kind == IntentKind.explore_dataset and objective is None,
            "language": ctx.language,
            "intent_text": case.intent.text,
            "objective": objective,
            # the outcome the researcher approved for this same question on this file: the
            # default this run proposes, shown as theirs and still theirs to change
            "earlier_outcome": earlier_outcome(ctx, objective),
            "problem": case.problem.text if case.problem else None,
            "domains": list(case.domains),
        },
        Actor.code,
    )
    put(ws, "limits", {name: getattr(ctx.settings, name) for name in LIMIT_FIELDS}, Actor.code)
    carry_earlier(ctx, ws)


def carry_earlier(ctx: RunContext, ws: Workspace) -> None:
    """What the researcher settled on this same file in earlier runs: their records, before any
    record of this run. Facts of the file, and an order only when it was settled against the
    exposure the researcher confirmed for this file (the exposure is not known to this stage
    before its question map; another exposure's order is Design's to apply)."""
    views = load_views(ctx)
    premises = views.premises if views is not None else []
    exposures = {
        p.record.value["column"]
        for p in premises
        if p.record.kind == QUESTION_COLUMN
        and p.record.subject.startswith("exposure:")
        and p.record.by == "researcher"
        and isinstance(p.record.value, dict)
        and p.record.value.get("column")
    }
    ledger.carry(ws, [p.record for p in premises if set(p.exposure) <= exposures])
    from logos_dataset.tools.provenance import carry_provenance  # noqa: PLC0415 - tools import us

    carry_provenance(ws)


def _extra_sources(ctx: RunContext) -> list[ExtraSource]:
    try:
        return [ExtraSource.model_validate(x) for x in ctx.params.get(EXTRA_SOURCES_PARAM) or []]
    except ValidationError as exc:
        raise StepError(
            "VALIDATION_ERROR", f"inputs.params.{EXTRA_SOURCES_PARAM} is not valid: {exc}"
        ) from None


def _source_ids(extras: list[ExtraSource]) -> dict[str, str]:
    """A readable id per extra source: its role, numbered when a role repeats."""
    seen: dict[str, int] = {}
    for extra in extras:
        seen[extra.role] = seen.get(extra.role, 0) + 1
    ids, count = {}, {}
    for extra in extras:
        count[extra.role] = count.get(extra.role, 0) + 1
        n = count[extra.role]
        ids[extra.artifact_id] = extra.role if seen[extra.role] == 1 else f"{extra.role}{n}"
    return ids


def _plan(ctx: RunContext) -> list[tuple[Planned, Path | None]]:
    """The sources the run came with, the primary first; empty when it came with no dataset."""
    info = local.dataset_info(ctx)
    files = [i for i in ctx.inputs if i.ref.schema_id == PLATFORM_DATASET]
    every_extra = _extra_sources(ctx)
    extras = [e for e in every_extra if e.role != DOCUMENTATION]
    ids = _source_ids(extras)
    by_artifact = {i.ref.artifact_id: i for i in files}
    if missing := [e.artifact_id for e in every_extra if e.artifact_id not in by_artifact]:
        raise StepError(
            "VALIDATION_ERROR", "These extra sources were not sent as inputs: " + ", ".join(missing)
        )
    named = {e.artifact_id for e in every_extra}
    own = [i for i in files if i.ref.artifact_id not in named]
    version = info.get("dataset_version_id")
    planned: list[tuple[Planned, Path | None]] = []
    # what a public import states of itself; a local file has none and the Platform sends none
    stated = {
        "citation": info.get("citation"),
        "source_url": info.get("source_url"),
        "doi": info.get("doi"),
    }
    if local.is_local(ctx):
        name = info.get("original_filename") or "dataset"
        primary = Planned(PRIMARY, "primary", name, info.get("license"), "local", version)
        planned.append((primary, None))
    elif own:
        name = info.get("original_filename") or own[0].path.name
        primary = Planned(
            PRIMARY, "primary", name, info.get("license"), "platform", version, **stated
        )
        planned.append((primary, own[0].path))
    if extras and not planned:
        raise StepError("VALIDATION_ERROR", "The run has extra sources but no primary dataset")
    for e in extras:
        extra = Planned(ids[e.artifact_id], e.role, e.filename, e.licence, "platform")
        planned.append((extra, by_artifact[e.artifact_id].path))
    return planned


def prelude_sources(ctx: RunContext, ws: Workspace) -> None:
    """Read every source the run came with. With none, record that there is none."""
    planned = _plan(ctx)
    if not planned:
        put(ws, "sources", [], Actor.code)
        return
    read_sources(ctx, ws, planned)


def _read_local(ctx: RunContext, planned: Planned) -> _Read:
    found = local.profile(ctx)
    info = SourceInfo(
        id=planned.id,
        role=planned.role,
        filename=planned.filename,
        sha256=found.report.source.sha256,
        rows=found.n_rows,
        columns=len(found.variables),
        licence=planned.licence,
        location="local",
        dataset_version_id=planned.dataset_version_id,
    )
    report = found.report.model_dump(mode="json")
    return _Read(info, report, found.variables, None, found.split, found.disclosure)


def _read_file(ctx: RunContext, planned: Planned, path: Path) -> _Read:
    with progress.reporting(ctx, progress.READING):
        loaded = read_dataset(path, planned.filename, ctx.settings.max_unpacked_bytes)
        tables.write_table(ctx, planned.id, loaded.frame, planned.filename)
        raw = tables.read_raw(ctx, planned.id)
        report = loaded.to_report()
        variables = profile(raw, Loaded.from_report(raw, report), ctx.settings)
        # the table the answers are computed over, made once here: jobs that start together would
        # each make their own copy of it
        tables.read_table(ctx, planned.id)
    public = planned.origin == "public"
    info = SourceInfo(
        id=planned.id,
        role=planned.role,
        filename=planned.filename,
        sha256=file_sha256(path),
        rows=len(raw),
        columns=len(raw.columns),
        licence=planned.licence,
        location="platform",
        dataset_version_id=planned.dataset_version_id,
        origin=planned.origin,
        tentative=public,
        citation=planned.citation,
        source_url=planned.source_url,
        doi=planned.doi,
    )
    return _Read(info, report, variables, raw)


@dataclass
class _Held:
    """What the jobs of one run's prelude hand to each other: the sources read, the answers over
    their tables and the split. The workspace holds aggregates only, so the tables and the raw
    answers stay here until the prelude ends."""

    planned: list[tuple[Planned, Path | None]]
    done: dict[str, _Read] = field(default_factory=dict)
    #: per source: the answers of quality and keys, and for the primary also hash
    surveyed: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    #: of the primary: per operation, its answer and the gap that tells of an answer it lacks
    optional: dict[str, tuple[dict[str, Any], str | None]] = field(default_factory=dict)
    split: Split | None = None
    screening: TableCall | None = None
    #: The anomalies of the words read as missing, which the first answer of the table gives
    tokens: list[dict[str, Any]] = field(default_factory=list)
    #: The cards put to the researcher beside the rest of the reading, until they are applied
    early: confirmations.Early | None = None
    #: How many jobs of the run work now (a job that waits for the researcher works), and when the
    #: last one ended: a run that works keeps its tables whatever other runs begin
    busy: int = 0
    touched: float = field(default_factory=time.monotonic)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @contextmanager
    def working(self) -> Iterator[None]:
        with self._lock:
            self.busy += 1
        try:
            yield
        finally:
            with self._lock:
                self.busy -= 1
                self.touched = time.monotonic()


#: The held state of each run whose prelude is running, by run id. The jobs of the prelude run on
#: separate threads and share it; the last job drops it.
_HELD: dict[str, _Held] = {}
#: The operations of the primary that a job answers on its own, in the order their gaps are told.
_OPTIONAL_OPS = ("missingness", "text_variants")


def _held(ctx: RunContext) -> _Held:
    try:
        return _HELD[str(ctx.run_id)]
    except KeyError:
        raise StepError(
            "PRELUDE_ORDER", "A job of the prelude ran before the job that reads the sources."
        ) from None


def _step_read(ctx: RunContext, ws: Workspace, held: _Held) -> None:
    """Read the sources (the primary first) and write what the file says of them."""
    for p, path in held.planned:
        if p.location == "local":
            held.done[p.id] = _read_local(ctx, p)
        else:
            assert path is not None  # a Platform source arrives as a file
            held.done[p.id] = _read_file(ctx, p, path)
    done = held.done
    put(ws, "sources", [r.info.model_dump(mode="json") for r in done.values()], Actor.code)
    put(ws, "columns", {sid: [v.name for v in r.variables] for sid, r in done.items()}, Actor.code)
    put(ws, "identifiers", {sid: _identifiers(r) for sid, r in done.items()}, Actor.code)


def _identifiers(read: _Read) -> list[str]:
    return [v.name for v in read.variables if v.kind == "identifier"]


def _step_survey(ctx: RunContext, ws: Workspace, held: _Held) -> None:
    """The quality and the candidate keys of every source, and the hash of the primary: what
    every later step and the recipe's provenance stand on."""
    quality: dict[str, Any] = {}
    keys: list[dict[str, Any]] = []
    for sid, read in held.done.items():
        calls = _required_calls(ctx, sid, _identifiers(read), read.variables)
        answers = [
            _settled(sid, asked, answer)[0]
            for asked, answer in zip(calls, tables.answered(ctx, ws, sid, calls), strict=True)
        ]
        held.surveyed[sid] = answers
        quality[sid] = answers[0]["quality"]
        keys += [
            {"source_id": sid, "column": column, **report}
            for column, report in answers[1]["keys"].items()
        ]
    put(ws, "profile", quality, Actor.code)
    if PRIMARY in held.surveyed:
        # the words read as missing come from the quality answer alone: the researcher can be
        # asked about them before the rest of the reading is done
        held.tokens = token_anomalies(held.surveyed[PRIMARY][0].get("token_words", []))
        put(ws, "anomalies", held.tokens, Actor.code)
    entries = [
        {"source_id": sid, "rows": r.info.rows, "columns": r.info.columns}
        for sid, r in held.done.items()
    ]
    put(ws, "table_model", {"tables": entries, "keys": keys, "joins": []}, Actor.code)
    held.screening = _screening_of(ctx, held)


def _step_optional(ctx: RunContext, ws: Workspace, held: _Held, op: str) -> None:
    """The answer of one operation of the primary that the stage can go on without."""
    read = held.done.get(PRIMARY)
    if read is None:
        return
    asked = _optional_calls(ctx, _identifiers(read), read.variables)[op]
    held.optional[op] = _settled(PRIMARY, asked, _optional_answer(ctx, ws, PRIMARY, asked))


def _step_split(ctx: RunContext, ws: Workspace, held: _Held) -> None:
    """The split of the primary's rows. It reads the table and its hash only, so it is drawn
    beside the answers the card waits for. A source on a runner arrives with its split."""
    read = held.done.get(PRIMARY)
    if read is None or read.split is not None or read.raw is None:
        return
    loaded = _loaded(held.planned[0][0], read)
    held.split = split_of(loaded, read.variables, ctx.settings, read.info.rows)


def _step_card(ctx: RunContext, ws: Workspace, held: _Held, split_later: bool = False) -> None:
    """The data card draft, the first dictionary, the empty recipe and the anomalies of the
    primary, from the answers the jobs before it gave. With ``split_later`` the card is written
    without waiting for the split of the rows: nothing the description of the columns reads is in
    it, and ``_step_card_split`` puts it into the card once the split is drawn."""
    read = held.done.get(PRIMARY)
    if read is None:
        return
    surveyed = held.surveyed[PRIMARY]
    answers = [surveyed[2], *(held.optional[op][0] for op in _OPTIONAL_OPS)]
    withheld = [gap for op in _OPTIONAL_OPS if (gap := held.optional[op][1])]
    _primary(
        ctx,
        ws,
        held.planned[0][0],
        read,
        answers,
        surveyed[0],
        withheld,
        read.split if split_later else held.split or read.split,
        draw_split=not split_later,
    )


def _step_card_split(ctx: RunContext, ws: Workspace, held: _Held) -> None:
    """Put the split of the rows into the card written without it. A source that arrived with its
    split has it in the card already. The card is changed in one step, so a description of the
    columns that writes it at the same time keeps what both wrote."""
    split = held.split
    if held.done.get(PRIMARY) is None or split is None:
        return
    ws.update("data_card", lambda card: to_jsonable({**card, "split": split}), Actor.code)


def _step_ask(ctx: RunContext, ws: Workspace, held: _Held) -> None:
    """Put the card of the suggestions the reading gives (the words read as missing, the key
    columns whose meaning a model wrote) as soon as the quality answer is in, while the other jobs
    go on: the same suggestions the card after the reading holds. It only asks: ``_step_apply``
    writes the answers once the card they feed is written. A researcher who is away is asked
    nothing: ``_primary`` closes the words."""
    read = held.done.get(PRIMARY)
    if read is None or policy_for(ws.ctx.request).presence is Presence.away:
        return
    items = [
        *confirmations.word_items(
            [(a, a["open_columns"]) for a in held.tokens if a["open_columns"]]
        ),
        *confirmations.key_items([_row(v) for v in read.variables]),
    ]
    if items:
        held.early = confirmations.ask_early(ctx, ws, items)


def _step_population(ctx: RunContext, ws: Workspace, held: _Held) -> None:
    """Ask who the question is about right after the card about the words, from the labels of the
    columns and the researcher's own question: no map and no model are needed. The answer is
    stored for the map to take. A run with no question, or that looks for its own, asks nothing;
    an answer already stored for these offers is not asked for again."""
    read = held.done.get(PRIMARY)
    question = population.question_of(ws)
    if read is None or question is None:
        return
    offered = population.offers_in([v.model_dump(mode="json") for v in read.variables], question)
    if offered and not population.stands(ws.get(population.ANSWER), offered):
        population_ask.ask_before_the_map(ctx, ws, offered)


def _step_apply(ctx: RunContext, ws: Workspace, held: _Held) -> None:
    """Write the answers of the card asked beside the reading."""
    if held.early is not None:
        confirmations.apply_early(ws, held.early)


def _step_harmonisation(ctx: RunContext, ws: Workspace, held: _Held) -> None:
    _harmonisation(ctx, ws, held.done)


def _step_documents(ctx: RunContext, ws: Workspace, held: _Held) -> None:
    _read_documents(ctx, ws, held.planned)


def _step_open_split(ctx: RunContext, ws: Workspace, held: _Held) -> None:
    """An open case has no question map to wait for: its rows are split from the table and its
    unit, so that a lead is read on exploration rows from the first step. The researcher's
    outcome, once declared, draws the split again with that column left out of the copies."""
    if held.done.get(PRIMARY) is not None and is_exploring(ws) and ws.get("split") is None:
        refresh_split(ctx, ws)


def _step_screening(ctx: RunContext, ws: Workspace, held: _Held) -> None:
    if held.screening is not None:
        screening = held.screening
        # every job of the prelude is done: the screening runs beside what follows
        screen.start_background(ws, lambda: _optional_answer(ctx, ws, PRIMARY, screening))


def read_sources(
    ctx: RunContext, ws: Workspace, planned: list[tuple[Planned, Path | None]]
) -> None:
    """Read the sources (the primary first) and write every object the prelude writes, one job
    after the other. The stage's own prelude runs the same jobs side by side (``PRELUDE_UNITS``)."""
    held = _Held(planned)
    _step_read(ctx, ws, held)
    _step_survey(ctx, ws, held)
    for op in _OPTIONAL_OPS:
        _step_optional(ctx, ws, held, op)
    _step_split(ctx, ws, held)
    _step_card(ctx, ws, held, split_later=True)
    _step_harmonisation(ctx, ws, held)
    _step_documents(ctx, ws, held)
    _step_card_split(ctx, ws, held)
    _step_open_split(ctx, ws, held)
    _step_screening(ctx, ws, held)


def _screening_of(ctx: RunContext, held: _Held) -> TableCall | None:
    read = held.done.get(PRIMARY)
    return None if read is None else _screening_call(ctx, _identifiers(read), read.variables)


def _read_documents(
    ctx: RunContext, ws: Workspace, planned: list[tuple[Planned, Path | None]]
) -> None:
    """The documentation of the run: its documentation sources and the texts beside the data file
    in a zip. A file that cannot be read becomes a gap of the data card."""
    paths = {i.ref.artifact_id: i.path for i in ctx.inputs}
    max_bytes = ctx.settings.document_max_bytes
    members: list[documents.Member] = []
    gaps: list[str] = []
    for extra in _extra_sources(ctx):
        if extra.role != DOCUMENTATION:
            continue
        source = paths[extra.artifact_id]
        # the size is read from the file system: a file above the limit is never loaded
        if source.stat().st_size > max_bytes:
            gaps.append(f"{extra.filename} was not read as documentation: it is too large.")
            continue
        members.append(documents.Member(extra.filename, "document", source.read_bytes()))
    primary, path = planned[0]
    card = ws.get("data_card")
    if path is not None and primary.filename.lower().endswith(".zip"):
        codebook = (card.get("source") or {}).get("codebook")
        columns = [v["name"] for v in card["variables"]]
        found, zip_gaps = documents.members_of_zip(path, codebook, max_bytes, columns)
        members += found
        gaps += zip_gaps
    names = [v["name"] for v in (card or {}).get("variables", [])]
    records, unread = documents.stored(
        members, ctx.settings.document_max_chars, names, ctx.settings.document_max_pages
    )
    if gaps or unread:
        put(ws, "data_card", {**card, "gaps": [*card["gaps"], *gaps, *unread]}, Actor.code)
    # the last write of the prelude to the card and the dictionary: the description of the columns
    # reads the documents, so it starts only when the card is whole
    put(ws, documents.DOCUMENTS, records, Actor.code)


#: What stands in for an anomaly answer the output firewall withheld: no anomaly from it.
_WITHOUT_ANSWER: dict[str, dict[str, Any]] = {
    "missingness": {},
    "text_variants": {"variants": []},
}
_RUNNER_FAILED = "RUNNER_FAILED"  # the code of ``local.run_job`` for a job that failed
#: The answer of a call whose job the runner failed. It names no cell.
_RUNNER_LOST = {"error": "the runner could not compute this answer"}


def _required_calls(
    ctx: RunContext, source_id: str, identifiers: list[str], variables: list[Variable]
) -> list[TableCall]:
    """Quality and candidate keys of every source, and for the primary its hash. They are what
    every later step and the recipe's provenance stand on: they go in one job when the table is on
    a runner, and a withheld one ends the stage with ``TableAnswerWithheld``."""
    s = ctx.settings
    calls = [
        tables.call(
            "quality",
            min_cell=s.min_cell,
            identifiers=identifiers,
            min_filled_share=s.duplicate_min_filled_share,
        ),
        tables.call("keys", columns=identifiers),
    ]
    if source_id == PRIMARY:
        calls.append(tables.call("hash"))
    return calls


def _optional_calls(
    ctx: RunContext, identifiers: list[str], variables: list[Variable]
) -> dict[str, TableCall]:
    """The numeric oddities and the text variants of the primary. Each goes in a job of its own,
    because a runner fails the whole job of an answer its firewall stops; it can be left out with
    a gap."""
    s = ctx.settings
    codes = {v.name: v.missing_values for v in variables if v.missing_values}
    return {
        "missingness": tables.call(
            "missingness",
            numeric=[v.name for v in variables if v.type == "numeric"],
            min_cell=s.min_cell,
            identifiers=identifiers,
            missing_codes=codes,
            max_columns=s.numeric_compare_max,
            outlier_distance=s.outlier_distance,
            skew_max=s.skew_max,
            ordinal_max_levels=s.ordinal_max_levels,
            threads=s.screening_threads,
            mixed_unit_ratio=s.mixed_unit_ratio,
        ),
        "text_variants": tables.call("text_variants"),
    }


def _screening_call(
    ctx: RunContext, identifiers: list[str], variables: list[Variable]
) -> TableCall:
    """The screening of the primary reads nothing the other answers give: the prelude starts it
    when every other job is done, and ``screen.settle`` records it."""
    codes = {v.name: v.missing_values for v in variables if v.missing_values}
    return screen.screening_call(
        ctx.settings,
        [v.name for v in variables if v.type == "numeric"],
        [v.name for v in variables if v.type == "date"],
        identifiers,
        codes,
        not_groups=[v.name for v in variables if v.kind in screen.NOT_GROUP_KINDS],
        no_value_names=screen.no_value_names([v.model_dump() for v in variables]),
    )


def _settled(source_id: str, asked: TableCall, answer: dict[str, Any]) -> tuple[dict, str | None]:
    """The answer to ``asked`` and the gap that tells of a missing one. An answer the output
    firewall withheld or the runner could not compute stands as no anomaly, with a gap, when the
    stage can go on without it; any other ends the stage."""
    lost = answer == _RUNNER_LOST
    if not (tables.is_withheld(answer) or lost):
        return answer, None
    if asked.op in _WITHOUT_ANSWER:
        who = "The runner could not compute" if lost else "The output firewall withheld"
        return _WITHOUT_ANSWER[asked.op], f"{who} the {asked.op} answer: no anomaly from it."
    raise tables.TableAnswerWithheld(source_id)


def _optional_answer(
    ctx: RunContext, ws: Workspace, source_id: str, call: TableCall
) -> dict[str, Any]:
    """The answer of one call the stage can go on without, in a job of its own: a job the runner
    failed (its firewall stopped the answer, or it broke) is ``_RUNNER_LOST``."""
    try:
        (answer,) = tables.answered(ctx, ws, source_id, [call])
    except StepError as error:
        if error.code != _RUNNER_FAILED:
            raise
        return dict(_RUNNER_LOST)
    return answer


def _found_units(variables: list[Variable], quality: dict[str, Any]) -> list[dict[str, Any]]:
    """The columns not named like an id whose values repeat and whose other columns stay constant
    within a value (``unit_candidates`` of the quality answer; an older runner answers none),
    each marked ``found``: a column with too few values to split by does not cancel the split."""
    named = {u["column"] for u in repeated_units(variables)}
    return [
        {**u, "found": True}
        for u in quality.get("unit_candidates") or []
        if u["column"] not in named
    ]


def _repeated(variables: list[Variable], quality: dict[str, Any]) -> list[dict[str, Any]]:
    """The columns that repeat a unit: those named like an id, then those found from the data."""
    return [*repeated_units(variables), *_found_units(variables, quality)]


def _found_unit_gaps(variables: list[Variable], quality: dict[str, Any]) -> list[str]:
    return [
        f"{u['column']} repeats and other columns stay constant within its values, so it looks "
        "like a unit of observation: the rows of one value stay in one part only when the split "
        "is by this column, and the analyses that treat rows as independent do not account for it"
        for u in _found_units(variables, quality)
    ]


def _loaded(planned: Planned, read: _Read) -> Loaded:
    """The table of the primary with what the file says of it and the Platform says of its
    dataset."""
    frame = read.raw if read.raw is not None else pd.DataFrame()
    loaded = Loaded.from_report(frame, read.report)
    loaded.source = loaded.source.model_copy(
        update={
            k: v
            for k, v in {
                "dataset_version_id": planned.dataset_version_id,
                "license": planned.licence,
                "citation": planned.citation,
            }.items()
            if v
        }
    )
    return loaded


def _primary(
    ctx: RunContext,
    ws: Workspace,
    planned: Planned,
    read: _Read,
    answers: list[dict[str, Any]],
    surveyed: dict[str, Any],
    withheld: list[str],
    split: Split | None,
    draw_split: bool = True,
) -> None:
    """The data card draft, the first dictionary, the empty recipe and the anomalies. ``split`` is
    the one already drawn for the table; without it the card draws it, unless ``draw_split`` is
    false and the split joins the card later (``_step_card_split``)."""
    hashed, missing, variants = answers
    loaded = _loaded(planned, read)
    params = ctx.params
    if planned.title and not local.dataset_info(ctx).get("name"):
        params = {**ctx.params, "dataset": {**local.dataset_info(ctx), "name": planned.title}}
    identifiers = [v.name for v in read.variables if v.kind == "identifier"]
    oddities, limit_gaps = numeric_anomalies(missing, identifiers)
    oddities += duplicate_anomalies(
        surveyed["quality"], ctx.settings.duplicate_share_max, ctx.settings.min_cell
    )
    # the words read as missing were recorded when the quality answer came; the card about them
    # may be open now, so they are kept as they stand and not made again
    oddities += [a for a in anomalies_of(ws) if a["kind"] == TOKEN_ANOMALY] or token_anomalies(
        surveyed.get("token_words", [])
    )
    gaps = [
        *loaded.gaps,
        *repeat_gaps(read.variables),
        *_found_unit_gaps(read.variables, surveyed["quality"]),
        *limit_gaps,
        *withheld,
    ]
    card = build_card(
        loaded,
        read.variables,
        ctx.settings,
        params,
        gaps,
        read.info.rows,
        split=split,
        disclosure=read.disclosure,
        imported_away=(
            planned.origin == "public" and policy_for(ws.ctx.request).presence is Presence.away
        ),
        draw_split=draw_split,
    )
    card.access.append(
        AccessRecord(actor="code", what="data checks and missingness patterns", rows="all")
    )
    put(ws, "data_card", card, Actor.code)
    carried = ledger.held(ws)
    put(
        ws,
        "dictionary",
        [ledger.with_carried(_row(v), carried) for v in read.variables],
        Actor.code,
    )
    put(ws, "sensitive", {"marks": code_marks(read.variables), "answers": {}}, Actor.code)
    put(ws, "repeated_units", _repeated(read.variables, surveyed["quality"]), Actor.code)
    put(ws, "plan_requirements", [], Actor.code)
    put(ws, "data_checks", {"checks": [], "runs": {}}, Actor.code)
    recipe = {
        "steps": [],
        "hash": hashed["hash"],
        "replayed_hash": hashed["hash"],
        "steps_digest": digest([]),
        "rows": hashed["rows"],
    }
    put(ws, "cleaning_recipe", recipe, Actor.code)
    texts = [
        {
            **v,
            "counts": suppress_counts(v["counts"], ctx.settings.min_cell),
            "text": f"{v['columns'][0]} holds text with curly quotes or odd spaces: one answer "
            "may count as two levels until a normalise_text step cleans it",
        }
        for v in variants["variants"]
    ]
    put(ws, "anomalies", [], Actor.code)
    put_anomalies(ws, oddities + texts + column_anomalies(read.variables))
    if policy_for(ws.ctx.request).presence is Presence.away:
        leave_open_words(ws)  # nobody can answer, and a run never waits for this answer
    if missing is _WITHOUT_ANSWER["missingness"]:
        screen.note_unchecked_anomalies(ws)
        return
    numeric = [v.name for v in read.variables if v.type == "numeric"]
    if read.info.rows < NEAR_COPY_ROWS:
        screen.note_uncompared(ws, numeric, _TOO_FEW_ROWS)
    elif past := numeric[ctx.settings.numeric_compare_max :]:
        screen.note_uncompared(ws, past, _NOT_COMPARED)


def _pairs_by_name(ctx: RunContext, ws: Workspace, source: str, names: list[str]) -> list[dict]:
    """Code pairs a column of the same name in both tables when enough of its levels overlap. A
    pair that overlaps less, or a column with another name, is left to the agent."""
    floor = ctx.settings.harmonise_min_overlap
    frame = tables.read_table(ctx, source)
    calls = [
        tables.call(
            "overlap",
            column=name,
            levels=sorted(level_set(frame[name])),
            numeric=is_numeric(frame[name]),
            value_map={},
        )
        for name in names
    ]
    return [
        {
            "primary_column": name,
            "validation_column": name,
            "value_map": {},
            "overlap": answer["overlap"],
        }
        for name, answer in zip(names, tables.answered(ctx, ws, PRIMARY, calls), strict=True)
        # a withheld answer leaves the pair to the agent, as a low overlap does
        if not tables.is_withheld(answer) and answer["overlap"] >= floor
    ]


def _harmonisation(ctx: RunContext, ws: Workspace, done: dict[str, _Read]) -> None:
    """With a validation source: the column names of both tables, those they share, and the pairs
    code can make from the shared names. The agent pairs the rest, which may carry other names."""
    validation = [sid for sid, r in done.items() if r.info.role == "validation"]
    if not validation or PRIMARY not in done:
        return
    other = [v.name for v in done[validation[0]].variables]
    theirs = set(other)
    same_name = [v.name for v in done[PRIMARY].variables if v.name in theirs]
    put(
        ws,
        "harmonisation",
        {
            "source_id": validation[0],
            "same_name": same_name,
            "validation_columns": other,
            "pairs": _pairs_by_name(ctx, ws, validation[0], same_name),
            "absent": [],
            "normalisation": NORMALISATION,
        },
        Actor.code,
    )


_MARK = {"llm": "model"}


def _mark(source: str | None, default: str = "code") -> str:
    return _MARK.get(source or "", source) or default


def _row(v: Variable) -> dict:
    """One dictionary row from what the file and the profile say. The label is the meaning when
    the file or a codebook gave one; a key-like column starts as a key."""
    key = v.kind == "identifier"
    marks = {"type": "code", "role": "code"}
    if v.label:
        marks["meaning"] = _mark(v.label_source, "file")
    return {
        "column": v.name,
        "meaning": v.label,
        "type": v.type,
        "measure": v.measure,
        "unit": None,
        "role": "key" if key else "other",
        "time_axis": None,
        "key_scope": "within_source" if key else None,
        "key_confirmed": False,
        "source_marks": marks,
    }


#: The steps of ``prelude_sources`` in plain order, for a caller that runs the prelude itself: a
#: test, a bench, the tool that imports a public dataset.
PRELUDE = [prelude_intent, prelude_sources]

#: Runs whose held state is kept at once; a run that ended in an error leaves its state behind.
_KEPT_RUNS = 4
#: Seconds a run does no work before its held state may be let go for the limit of runs.
_IDLE_S = 30.0


def _let_go_of_idle_runs(keep: str) -> None:
    """Let the oldest runs that do no work go until ``_KEPT_RUNS`` remain: a run that works or
    waits for the researcher is never one of them, nor the run ``keep`` that begins now."""
    now = time.monotonic()
    idle = [
        run
        for run, held in list(_HELD.items())
        if run != keep and held.busy == 0 and now - held.touched >= _IDLE_S
    ]
    for stale in idle[: max(0, len(_HELD) - _KEPT_RUNS)]:
        del _HELD[stale]


def _begin(ctx: RunContext, ws: Workspace) -> None:
    """The first job: plan the sources and read them. A run with none reads nothing."""
    planned = _plan(ctx)
    held = _Held(planned)
    _HELD[str(ctx.run_id)] = held
    _let_go_of_idle_runs(str(ctx.run_id))
    if not planned:
        put(ws, "sources", [], Actor.code)
        return
    with held.working():
        _step_read(ctx, ws, held)


def _job(step: Callable[[RunContext, Workspace, _Held], None]) -> Callable[[Any, Any], None]:
    """A job of the prelude that works on what the first job held; a run with no source has none."""

    def run(ctx: RunContext, ws: Workspace) -> None:
        held = _held(ctx)
        if held.planned:
            with held.working():
                step(ctx, ws, held)

    return run


def _screening(ctx: RunContext, ws: Workspace) -> None:
    """The screening starts beside what follows."""
    held = _held(ctx)
    if held.planned:
        with held.working():
            _step_screening(ctx, ws, held)


def _applied(ctx: RunContext, ws: Workspace) -> None:
    """The last job: the answer of the card is written and the tables are let go."""
    held = _held(ctx)
    if held.planned:
        with held.working():
            _step_apply(ctx, ws, held)
    _HELD.pop(str(ctx.run_id), None)


def _unit(
    key: str,
    run: Callable[[Any, Any], None],
    after: tuple[str, ...] = (),
    reads: tuple[str, ...] = (),
    writes: tuple[str, ...] = (),
    feeds_question: bool = False,
    asks: bool = False,
) -> Unit:
    return Unit(
        "prelude",
        key,
        run,
        reads=frozenset(reads),
        writes=frozenset(writes),
        after=after,
        feeds_question=feeds_question,
        slot="gate" if asks else None,
        asks=asks,
    )


#: What the jobs of the prelude write besides ``sources``, so that two of them never put one
#: object at once. The card is whole when its job and the documents job have ended.
_CARD_OBJECTS = (
    "data_card",
    "dictionary",
    "sensitive",
    "repeated_units",
    "plan_requirements",
    "data_checks",
    "cleaning_recipe",
    "anomalies",
    "findings",
    screen.SKIPPED_CHECKS,
    screen.READ_CLEAR,
)

#: The prelude as units of the harness scheduler. The quality answer comes first, because the first
#: question needs it alone: the card about the words read as missing is put to the researcher the
#: moment it is in (``ask``, which holds no room of the machine while a person answers). After it
#: the split, the numeric oddities, the text variants and the validation pairs are independent and
#: run side by side up to the stage's ``concurrency``. The card waits for the answers of the
#: table but not for the split (the description of the columns reads nothing of it), the documents
#: for the card, the split joins the card (``card_split``) when it is drawn and the documents are
#: written, the screening starts after that, and the answer of
#: the researcher is written last (``apply``): the screening writes the same findings, so it is
#: written once the screening is under way, never beside it. With ``concurrency`` 1 the units run in
#: this order, one at a time, and the question comes after the reading, as it did before.
PRELUDE_UNITS = [
    _unit("prelude_intent", prelude_intent, writes=("intent", "limits", "decisions")),
    _unit("read", _begin, writes=("sources", "columns", "identifiers")),
    _unit(
        "survey",
        _job(_step_survey),
        after=("read",),
        reads=("sources",),
        writes=("profile", "table_model", "anomalies"),
    ),
    _unit("split", _job(_step_split), after=("survey",)),
    *(
        _unit(
            op,
            _job(lambda ctx, ws, held, op=op: _step_optional(ctx, ws, held, op)),
            after=("survey",),
            reads=("sources",),
        )
        for op in _OPTIONAL_OPS
    ),
    _unit(
        "card",
        _job(lambda ctx, ws, held: _step_card(ctx, ws, held, split_later=True)),
        after=("survey", *_OPTIONAL_OPS),
        reads=("intent", "limits", "sources", "columns"),
        writes=_CARD_OBJECTS,
    ),
    _unit(
        "documents",
        _job(_step_documents),
        after=("card",),
        reads=("data_card",),
        writes=("data_card", documents.DOCUMENTS),
    ),
    # declared after the documents, which write the card too: it puts the split into the card once
    # both are done, and the screening, which reads the card, starts after it
    _unit(
        "card_split",
        _job(_step_card_split),
        after=("card", "split"),
        reads=("data_card",),
        writes=("data_card",),
    ),
    _unit(
        "harmonisation",
        _job(_step_harmonisation),
        after=("survey",),
        reads=("sources",),
        writes=("harmonisation",),
    ),
    _unit(
        "open_split",
        _job(_step_open_split),
        after=("documents", "card_split"),
        reads=("data_card",),
        writes=("split", "pair_complete", ZERO_COUNTS, table_profile.OBJECT),
    ),
    _unit(
        "screening", _screening, after=("documents", "card_split", "harmonisation", "open_split")
    ),
    _unit("ask", _job(_step_ask), after=("survey",), feeds_question=True, asks=True),
    _unit(
        "population",
        _job(_step_population),
        after=("ask",),
        writes=(population.ANSWER,),
        feeds_question=True,
        asks=True,
    ),
    _unit(
        "apply",
        _applied,
        after=("ask", "population", "card", "screening"),
        writes=("anomalies", "findings", "dictionary", confirmations.OBJECT),
    ),
]
