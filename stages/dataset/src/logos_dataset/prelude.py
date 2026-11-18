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

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from logos_contract import EXTRA_SOURCES_PARAM, PLATFORM_DATASET, ExtraSource, TableCall
from logos_contract.actions import Presence
from logos_contract.artifacts import AccessRecord, Disclosure, Split, Variable
from logos_contract.case import IntentKind
from logos_engine import RunContext, StepError
from logos_engine.harness import Actor, Workspace, policy_for
from logos_tables.harmonise import is_numeric, level_set
from logos_tables.numeric_anomalies import NEAR_COPY_ROWS
from logos_tables.profiling import profile, repeat_gaps, repeated_units
from logos_tables.quality import suppress_counts
from logos_tables.reading import Loaded
from pydantic import ValidationError

from logos_dataset import documents, local, progress, screen, tables
from logos_dataset.anomalies import (
    column_anomalies,
    duplicate_anomalies,
    numeric_anomalies,
    token_anomalies,
)
from logos_dataset.card import build_card
from logos_dataset.case import objective_of, read_case
from logos_dataset.data.sources import Location, Origin, Role, SourceInfo, file_sha256
from logos_dataset.derived import digest
from logos_dataset.reading import read_dataset
from logos_dataset.sensitive import code_marks
from logos_dataset.words import leave_open_words
from logos_dataset.workspace import LIMIT_FIELDS, PRIMARY, put, put_anomalies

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
    """The case and the thresholds. A check sees no settings, so they go into the workspace."""
    case = read_case(ctx)
    put(
        ws,
        "intent",
        {
            "kind": case.intent.kind.value,
            "exploring": case.intent.kind == IntentKind.explore_dataset,
            "objective": objective_of(case),
            "problem": case.problem.text if case.problem else None,
            "domains": list(case.domains),
        },
        Actor.code,
    )
    put(ws, "limits", {name: getattr(ctx.settings, name) for name in LIMIT_FIELDS}, Actor.code)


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
    if local.is_local(ctx):
        name = info.get("original_filename") or "dataset"
        primary = Planned(PRIMARY, "primary", name, info.get("license"), "local", version)
        planned.append((primary, None))
    elif own:
        name = info.get("original_filename") or own[0].path.name
        primary = Planned(PRIMARY, "primary", name, info.get("license"), "platform", version)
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
    )
    return _Read(info, report, variables, raw)


def read_sources(
    ctx: RunContext, ws: Workspace, planned: list[tuple[Planned, Path | None]]
) -> None:
    """Read the sources (the primary first) and write every object the prelude writes."""
    done: dict[str, _Read] = {}
    for p, path in planned:
        if p.location == "local":
            done[p.id] = _read_local(ctx, p)
        else:
            assert path is not None  # a Platform source arrives as a file
            done[p.id] = _read_file(ctx, p, path)
    put(ws, "sources", [r.info.model_dump(mode="json") for r in done.values()], Actor.code)
    put(ws, "columns", {sid: [v.name for v in r.variables] for sid, r in done.items()}, Actor.code)
    identifiers = {
        sid: [v.name for v in r.variables if v.kind == "identifier"] for sid, r in done.items()
    }
    put(ws, "identifiers", identifiers, Actor.code)
    quality: dict[str, Any] = {}
    keys: list[dict[str, Any]] = []
    screening: TableCall | None = None
    for sid, r in done.items():
        answers, withheld, asked = _survey(ctx, ws, sid, identifiers[sid], r.variables)
        screening = asked or screening
        quality[sid] = answers[0]["quality"]
        q = quality[sid]
        if q.get("duplicate_rows") is None:
            withheld.append("near-zero duplicates withheld")
        for dimension, reason in (
            ("completeness", "near_complete"),
            ("uniqueness", "near_unique"),
            ("uniqueness", "pending"),
        ):
            if any(
                dims.get(dimension, {}).get("reason") == reason
                for dims in q.get("columns", {}).values()
            ):
                withheld.append(f"{reason} {dimension} withheld")
        keys += [
            {"source_id": sid, "column": column, **report}
            for column, report in answers[1]["keys"].items()
        ]
        if sid == PRIMARY:
            _primary(ctx, ws, planned[0][0], r, answers[2:], answers[0], withheld)
    put(ws, "profile", quality, Actor.code)
    entries = [
        {"source_id": sid, "rows": r.info.rows, "columns": r.info.columns}
        for sid, r in done.items()
    ]
    put(ws, "table_model", {"tables": entries, "keys": keys, "joins": []}, Actor.code)
    _harmonisation(ctx, ws, done)
    _read_documents(ctx, ws, planned)
    if screening is not None:
        # every job of the prelude is done: the screening runs beside what follows
        screen.start_background(ws, lambda: _optional_answer(ctx, ws, PRIMARY, screening))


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
    records, unread = documents.stored(members, ctx.settings.document_max_chars, names)
    put(ws, documents.DOCUMENTS, records, Actor.code)
    if gaps or unread:
        put(ws, "data_card", {**card, "gaps": [*card["gaps"], *gaps, *unread]}, Actor.code)


#: What stands in for an anomaly answer the output firewall withheld: no anomaly from it.
_WITHOUT_ANSWER: dict[str, dict[str, Any]] = {
    "missingness": {},
    "text_variants": {"variants": []},
}
_RUNNER_FAILED = "RUNNER_FAILED"  # the code of ``local.run_job`` for a job that failed
#: The answer of a call whose job the runner failed. It names no cell.
_RUNNER_LOST = {"error": "the runner could not compute this answer"}


def _survey(
    ctx: RunContext,
    ws: Workspace,
    source_id: str,
    identifiers: list[str],
    variables: list[Variable],
) -> tuple[list[dict[str, Any]], list[str], TableCall | None]:
    """Quality and candidate keys of every source; for the primary also its hash, the numeric
    oddities, the text variants and the screening, with the gaps of the answers the output firewall
    withheld or the runner could not compute. Quality, keys and hash are what every later step and
    the recipe's provenance stand on: they go in one job when the table is on a runner, and a
    withheld one ends the stage with ``TableAnswerWithheld``. Each other answer goes in a job of its
    own, because a runner fails the whole job of an answer its firewall stops; it can be left out
    with a gap."""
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
    optional: list[TableCall] = []
    screening: TableCall | None = None
    if source_id == PRIMARY:
        numeric = [v.name for v in variables if v.type == "numeric"]
        codes = {v.name: v.missing_values for v in variables if v.missing_values}
        calls.append(tables.call("hash"))
        optional = [
            tables.call(
                "missingness",
                numeric=numeric,
                min_cell=s.min_cell,
                identifiers=identifiers,
                missing_codes=codes,
                max_columns=s.numeric_compare_max,
                outlier_distance=s.outlier_distance,
                skew_max=s.skew_max,
                threads=s.screening_threads,
                mixed_unit_ratio=s.mixed_unit_ratio,
            ),
            tables.call("text_variants"),
        ]
        # the screening reads nothing the other answers give: ``read_sources`` starts it when
        # every other job is done, and ``screen.settle`` records it
        screening = screen.screening_call(
            s,
            numeric,
            [v.name for v in variables if v.type == "date"],
            identifiers,
            codes,
            not_groups=[v.name for v in variables if v.kind in screen.NOT_GROUP_KINDS],
            no_value_names=screen.no_value_names([v.model_dump() for v in variables]),
        )
    if local.is_local(ctx) and source_id == PRIMARY:
        for c in calls:
            local.require_capability(ctx, c.op)
    answered = tables.answered(ctx, ws, source_id, calls)
    for asked, answer in zip(calls, answered, strict=True):
        if tables.is_not_computed(answer):
            raise local.missing_core(asked.op)
    levels_withheld = any("levels_withheld" in v.flags for v in variables)
    answered += [
        {"variants": []}
        if c.op == "text_variants" and levels_withheld
        else _optional_answer(ctx, ws, source_id, c)
        for c in optional
    ]
    answers: list[dict[str, Any]] = []
    gaps: list[str] = []
    for asked, answer in zip([*calls, *optional], answered, strict=True):
        if tables.is_not_computed(answer):
            gaps.append(answer["error"])
            answers.append(_WITHOUT_ANSWER.get(asked.op, answer))
            continue
        lost = answer == _RUNNER_LOST
        if not (tables.is_withheld(answer) or lost):
            answers.append(answer)
        elif asked.op in _WITHOUT_ANSWER:
            answers.append(_WITHOUT_ANSWER[asked.op])
            who = "The runner could not compute" if lost else "The output firewall withheld"
            gaps.append(f"{who} the {asked.op} answer: no anomaly from it.")
        else:
            raise tables.TableAnswerWithheld(source_id)
    return answers, gaps, screening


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


def _primary(
    ctx: RunContext,
    ws: Workspace,
    planned: Planned,
    read: _Read,
    answers: list[dict[str, Any]],
    surveyed: dict[str, Any],
    withheld: list[str],
) -> None:
    """The data card draft, the first dictionary, the empty recipe and the anomalies."""
    hashed, missing, variants = answers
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
    params = ctx.params
    if planned.title and not local.dataset_info(ctx).get("name"):
        params = {**ctx.params, "dataset": {**local.dataset_info(ctx), "name": planned.title}}
    identifiers = [v.name for v in read.variables if v.kind == "identifier"]
    oddities, limit_gaps = numeric_anomalies(missing, identifiers)
    oddities += duplicate_anomalies(
        surveyed["quality"], ctx.settings.duplicate_share_max, ctx.settings.min_cell
    )
    oddities += token_anomalies(surveyed.get("token_words", []))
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
        split=read.split,
        disclosure=read.disclosure,
        imported_away=(
            planned.origin == "public" and policy_for(ws.ctx.request).presence is Presence.away
        ),
    )
    card.access.append(
        AccessRecord(actor="code", what="data checks and missingness patterns", rows="all")
    )
    put(ws, "data_card", card, Actor.code)
    put(ws, "dictionary", [_row(v) for v in read.variables], Actor.code)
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
        if not tables.is_withheld(answer)
        and not tables.is_not_computed(answer)
        and answer["overlap"] >= floor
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


PRELUDE = [prelude_intent, prelude_sources]
