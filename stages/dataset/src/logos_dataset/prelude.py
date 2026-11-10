"""The code that runs before the agent: intent and limits, then the sources. For each source:
its file read and hashed (or, for a file on the researcher's machine, profiled by their runner),
the profile and the five quality dimensions, the candidate keys; for the primary also the data
card draft, the first dictionary, the anomalies code can find and the recipe hash. Everything
here is code over the tables; a model sees nothing yet.

A run with no dataset reads nothing: its ``sources`` item stays red until the agent imports a
public dataset, and ``read_sources`` then reads that one exactly as the prelude reads a source the
run came with."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
from logos_contract import EXTRA_SOURCES_PARAM, PLATFORM_DATASET, ExtraSource
from logos_contract.actions import Presence
from logos_contract.artifacts import AccessRecord, Disclosure, Split, Variable
from logos_contract.case import IntentKind
from logos_engine import RunContext, StepError
from logos_engine.harness import Actor, Workspace, policy_for
from logos_tables.harmonise import is_numeric, level_set
from logos_tables.masks import TOKEN_ANOMALY
from logos_tables.profiling import profile, repeat_gaps, repeated_units
from logos_tables.quality import suppress_counts
from logos_tables.reading import Loaded
from pydantic import ValidationError

from logos_dataset import documents, local, screen, tables
from logos_dataset.card import build_card
from logos_dataset.case import objective_of, read_case
from logos_dataset.data.sources import Location, Origin, Role, SourceInfo, file_sha256
from logos_dataset.derived import digest
from logos_dataset.reading import read_dataset
from logos_dataset.sensitive import code_marks
from logos_dataset.workspace import LIMIT_FIELDS, PRIMARY, put, put_anomalies

NORMALISATION = "straight quotes, plain spaces, single spacing, no edge whitespace"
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
    for sid, r in done.items():
        answers, withheld = _survey(ctx, ws, sid, identifiers[sid], r.variables)
        quality[sid] = answers[0]["quality"]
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
        found, zip_gaps = documents.members_of_zip(path, codebook, max_bytes)
        members += found
        gaps += zip_gaps
    records, unread = documents.stored(members, ctx.settings.document_max_chars)
    put(ws, documents.DOCUMENTS, records, Actor.code)
    if gaps or unread:
        put(ws, "data_card", {**card, "gaps": [*card["gaps"], *gaps, *unread]}, Actor.code)


#: What stands in for an anomaly answer the output firewall withheld: no anomaly from it.
_WITHOUT_ANSWER: dict[str, dict[str, Any]] = {
    "missingness": {},
    "text_variants": {"variants": []},
}


def _survey(
    ctx: RunContext,
    ws: Workspace,
    source_id: str,
    identifiers: list[str],
    variables: list[Variable],
) -> tuple[list[dict[str, Any]], list[str]]:
    """Quality and candidate keys of every source; for the primary also its hash, the numeric
    oddities, the text variants and the screening, with the gaps of the answers the output firewall
    withheld. One job when the table is on a runner. The anomaly
    answers can be left out with a gap. Quality, keys and hash are what every later step and the
    recipe's provenance stand on, so a withheld one ends the stage with ``TableAnswerWithheld``."""
    s = ctx.settings
    calls = [
        tables.call("quality", min_cell=s.min_cell, identifiers=identifiers),
        tables.call("keys", columns=identifiers),
    ]
    if source_id == PRIMARY:
        numeric = [v.name for v in variables if v.type == "numeric"]
        calls += [
            tables.call("hash"),
            tables.call(
                "missingness",
                numeric=numeric,
                min_cell=s.min_cell,
                identifiers=identifiers,
                missing_codes={v.name: v.missing_values for v in variables if v.missing_values},
                max_columns=s.numeric_compare_max,
                outlier_distance=s.outlier_distance,
                skew_max=s.skew_max,
            ),
            tables.call("text_variants"),
            screen.screening_call(
                s, numeric, [v.name for v in variables if v.type == "date"], identifiers
            ),
        ]
    answers: list[dict[str, Any]] = []
    gaps: list[str] = []
    for asked, answer in zip(calls, tables.answered(ctx, ws, source_id, calls), strict=True):
        if not tables.is_withheld(answer) or asked.op == "screening":
            # a withheld screening goes on as it is: ``screen`` publishes it as a screening that
            # could not run, with its reason, where a stand-in would read as a clean one
            answers.append(answer)
        elif asked.op in _WITHOUT_ANSWER:
            answers.append(_WITHOUT_ANSWER[asked.op])
            gaps.append(f"The output firewall withheld the {asked.op} answer: no anomaly from it.")
        else:
            raise tables.TableAnswerWithheld(source_id)
    return answers, gaps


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
    hashed, missing, variants, screened = answers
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
        *screen.card_gaps(screened),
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
            "text": f"{v['columns'][0]} holds text with curly quotes or odd spaces: one answer "
            "may count as two levels until a normalise_text step cleans it",
        }
        for v in variants["variants"]
    ]
    put(ws, "anomalies", [], Actor.code)
    put_anomalies(ws, oddities + texts + column_anomalies(read.variables))
    screen.record(ws, screened)


_COLUMN_REASONS = {
    "outside_scope": "{name} holds free text, which is outside the supported scope: the stage "
    "reads categorical and numeric columns, so do not use it as a variable of the analysis",
    "measure_assumed": "{name} holds whole numbers, read as an ordered scale: they may be codes "
    "of a nominal scale (for example region 1, 2, 3), so confirm the measure before you use it",
    "possible_pii": "{name} may identify a person (its name or values look like personal data), "
    "so check that you may use it and leave it out of the analysis unless you need it",
}


def column_anomalies(variables: list[Variable]) -> list[dict[str, Any]]:
    """One anomaly per column that the profile flagged as free text, as an assumed measure or as
    possible personal data."""
    return [
        {
            "id": f"{kind}:{v.name}",
            "kind": kind,
            "columns": [v.name],
            "text": reason.format(name=v.name),
            "source": "code",
        }
        for v in variables
        for kind, reason in _COLUMN_REASONS.items()
        if kind in v.flags
    ]


def _value_text(item: dict[str, Any]) -> str:
    value = float(item["value"])
    shown = str(int(value)) if value == int(value) else repr(value)
    return f"-{shown}" if item.get("negative") else shown


def duplicate_anomalies(
    quality: dict[str, Any], share_max: float, min_cell: int
) -> list[dict[str, Any]]:
    """One anomaly when the share of rows identical to an earlier row is above ``share_max``.
    The count shows only from ``min_cell`` rows; the share is never shown."""
    rows, duplicates = quality.get("rows") or 0, quality.get("duplicate_rows") or 0
    if not rows or duplicates / rows <= share_max:
        return []
    shown = suppress_counts({"n_rows": duplicates}, min_cell)["n_rows"]
    held = f"{shown} rows" if shown is not None else "some rows"
    return [
        {
            "id": "duplicate_rows",
            "kind": "duplicate_rows",
            "columns": [],
            "counts": {"n_rows": shown},
            "text": f"{held} repeat an earlier row in every column but the row identifiers, more "
            f"than chance explains and more than {share_max:.0%} of the table: the same record "
            "may be entered twice, which counts it twice in every analysis",
            "source": "code",
        }
    ]


def token_anomalies(words: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One anomaly per word such as ``None`` or ``NA`` that at least ``min_cell`` rows of a text
    column hold and that was read as missing. The word may be an answer (a sleep disorder named
    "None"): the recipe step ``keep_word_as_level`` keeps it, ``set_missing_codes`` confirms it
    as missing. No value of a row is named."""
    return [
        {
            "id": f"{TOKEN_ANOMALY}:{w['column']}:{w['levels'][0]}",
            "kind": TOKEN_ANOMALY,
            "columns": [w["column"]],
            "counts": w["counts"],
            "levels": w["levels"],
            "text": f"{w['column']} holds the word {w['levels'][0]} in "
            f"{w['counts']['n_rows']} rows and it was read as missing: if it is an answer, keep it "
            "as a level; if it means no answer, confirm it as missing",
            "source": "code",
        }
        for w in words
    ]


def numeric_anomalies(
    answer: dict[str, Any], identifiers: Collection[str] = ()
) -> tuple[list[dict[str, Any]], list[str]]:
    """The anomalies of the suspect codes, near-copies, unit shifts and extreme values that the
    table op found (an identifier column has no extreme values), and the gap to record when the
    comparison of columns was limited. An older runner answers none of them."""
    found: list[dict[str, Any]] = []
    for item in answer.get("suspect_codes", []):
        column, value, rows = item["column"], _value_text(item), item["n_rows"]
        held = f"{rows} rows" if rows is not None else "some rows"
        found.append(
            {
                "id": f"code:{column}:{value}",
                "kind": "suspect_code",
                "columns": [column],
                "value": value,
                "counts": {"n_rows": rows},
                "text": f"{column} holds the value {value} in {held}, far from the rest of the "
                "column: it may be a code for a missing or invalid answer",
                "source": "code",
            }
        )
    copies = answer.get("near_copies", {})
    for first, second in copies.get("pairs", []):
        found.append(
            {
                "id": f"near_copy:{first}+{second}",
                "kind": "near_copy",
                "columns": [first, second],
                "text": f"{first} and {second} move almost together: one may be derived from the "
                "other or recorded after it, so it may be leakage",
                "source": "code",
            }
        )
    for item in answer.get("scale_shifts", []):
        column, by, levels = item["column"], item["by"], item["levels"]
        found.append(
            {
                "id": f"scale:{column}:by:{by}",
                "kind": "scale_shift",
                "columns": [column, by],
                "levels": levels,
                "power": item["power"],
                "text": f"{column} looks recorded in another unit where {by} is "
                f"{', '.join(levels)}: the groups differ by about a power of ten ({item['power']})",
                "source": "code",
            }
        )
    for item in answer.get("unit_breaks", []):
        column, by, cut = item["column"], item["by"], item["cut"]
        found.append(
            {
                "id": f"break:{column}:by:{by}",
                "kind": "unit_break",
                "columns": [column, by],
                "cut": cut,
                "text": f"{column} changes sharply where {by} reaches {cut:.0f}, and its spread "
                "changes with it: this looks like a unit change, so values on the two sides are "
                "not comparable until you know the unit of each",
                "source": "code",
            }
        )
    for item in answer.get("extremes", []):
        column, rows = item["column"], item["n_beyond"]
        if column in identifiers:
            continue
        parts = []
        if item.get("n_beyond") != 0:
            held = f"{rows} values" if rows is not None else "some values"
            parts.append(f"{held} lie very far from the middle of the column")
        if item["lopsided"]:
            side = "left" if item.get("negative") else "right"
            parts.append(f"its middle is lopsided, with a long {side} tail")
        found.append(
            {
                "id": f"extreme:{column}",
                "kind": "extreme_values",
                "columns": [column],
                "counts": {"n_rows": rows},
                "skew": item["skew"],
                "text": f"{column}: {' and '.join(parts)}; a mean or a regression on it may follow "
                "a few rows, so read it with a robust measure or state the limit",
                "source": "code",
            }
        )
    gaps = []
    if copies.get("limited"):
        gaps.append(
            f"near-copies and unit shifts were compared in the first {copies['compared']} "
            "numeric columns only"
        )
    return found, gaps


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


PRELUDE = [prelude_intent, prelude_sources]
