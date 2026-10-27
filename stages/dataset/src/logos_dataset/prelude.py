"""The code that runs before the agent: intent and limits, sources, profile and quality, table
model, anomalies, the data card draft and the first dictionary. Everything here is code over the
tables; a model sees nothing yet."""

from __future__ import annotations

import pandas as pd
from logos_contract import EXTRA_SOURCES_PARAM, PLATFORM_DATASET, ExtraSource
from logos_contract.artifacts import AccessRecord, Variable
from logos_contract.case import IntentKind
from logos_engine import RunContext, StepError
from logos_engine.harness import Actor, Workspace
from logos_tables.profiling import profile, repeat_gaps
from logos_tables.reading import Loaded
from pydantic import ValidationError

from logos_dataset import local, tables
from logos_dataset.card import build_card
from logos_dataset.case import objective_of, read_case
from logos_dataset.data.harmonise import normalise_text, same_name_pairs
from logos_dataset.data.quality import missingness_patterns, profile_quality
from logos_dataset.data.recipe import frame_hash
from logos_dataset.data.sources import SourceInfo, file_sha256
from logos_dataset.data.table_model import key_report
from logos_dataset.derived import digest
from logos_dataset.reading import read_dataset
from logos_dataset.workspace import LIMIT_FIELDS, PRIMARY, put, put_anomalies, sources_of

NOT_YET = "is not yet supported by this engine version"
NORMALISATION = "straight quotes, plain spaces, single spacing, no edge whitespace"


def _extra_sources(ctx: RunContext) -> list[ExtraSource]:
    try:
        return [ExtraSource.model_validate(x) for x in ctx.params.get(EXTRA_SOURCES_PARAM) or []]
    except ValidationError as exc:
        raise StepError(
            "VALIDATION_ERROR", f"inputs.params.{EXTRA_SOURCES_PARAM} is not valid: {exc}"
        ) from None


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


def _source_ids(extras: list[ExtraSource]) -> dict[str, str]:
    """A readable id per extra source: its role, numbered when a role repeats."""
    ids, seen = {}, {}
    for extra in extras:
        seen[extra.role] = seen.get(extra.role, 0) + 1
    count: dict[str, int] = {}
    for extra in extras:
        count[extra.role] = count.get(extra.role, 0) + 1
        n = count[extra.role]
        ids[extra.artifact_id] = extra.role if seen[extra.role] == 1 else f"{extra.role}{n}"
    return ids


def prelude_sources(ctx: RunContext, ws: Workspace) -> None:
    """Read each source once, hash its file, record its licence and role, store its table."""
    if local.is_local(ctx):
        raise StepError("VALIDATION_ERROR", f"A dataset on a local runner {NOT_YET}")
    files = [i for i in ctx.inputs if i.ref.schema_id == PLATFORM_DATASET]
    if not files:
        raise StepError("VALIDATION_ERROR", f"A run with no dataset {NOT_YET}")
    extras = _extra_sources(ctx)
    ids = _source_ids(extras)
    by_artifact = {i.ref.artifact_id: i for i in files}
    missing = [e.artifact_id for e in extras if e.artifact_id not in by_artifact]
    if missing:
        raise StepError(
            "VALIDATION_ERROR", "These extra sources were not sent as inputs: " + ", ".join(missing)
        )
    own = [i for i in files if i.ref.artifact_id not in ids]
    if not own:
        raise StepError("VALIDATION_ERROR", "The run has extra sources but no primary dataset")
    info = ctx.params.get("dataset") or {}
    plan = [(PRIMARY, "primary", own[0], info.get("original_filename"), info.get("license"))]
    plan += [
        (ids[e.artifact_id], e.role, by_artifact[e.artifact_id], e.filename, e.licence)
        for e in extras
    ]
    records, reports = [], {}
    for source_id, role, file, filename, licence in plan:
        name = filename or file.path.name
        loaded = read_dataset(file.path, name, ctx.settings.max_unpacked_bytes)
        if source_id == PRIMARY and info.get("dataset_version_id"):
            loaded.source = loaded.source.model_copy(
                update={"dataset_version_id": info["dataset_version_id"]}
            )
        tables.write_table(ctx, source_id, loaded.frame, name)
        records.append(
            SourceInfo(
                id=source_id,
                role=role,
                filename=name,
                sha256=file_sha256(file.path),
                rows=len(loaded.frame),
                columns=len(loaded.frame.columns),
                licence=licence,
                location="platform",
            ).model_dump(mode="json")
        )
        reports[source_id] = loaded.to_report()
    put(ws, "sources", records, Actor.code)
    put(ws, "ingest", reports, Actor.code)


def prelude_profile(ctx: RunContext, ws: Workspace) -> None:
    """The five quality dimensions of every column of every source, the data card draft and the
    first dictionary of the primary table, and the identifier columns of each source."""
    quality, identifiers = {}, {}
    for source in sources_of(ws):
        source_id = source["id"]
        raw = tables.read_raw(ctx, source_id)
        loaded = Loaded.from_report(raw, (ws.get("ingest") or {})[source_id])
        variables = profile(raw, loaded, ctx.settings)
        quality[source_id] = profile_quality(
            tables.read_table(ctx, source_id), ctx.settings.min_cell
        )
        identifiers[source_id] = [v.name for v in variables if v.kind == "identifier"]
        if source_id == PRIMARY:
            _draft_card(ctx, ws, raw, loaded, variables)
    put(ws, "profile", quality, Actor.code)
    put(ws, "identifiers", identifiers, Actor.code)


def _draft_card(
    ctx: RunContext, ws: Workspace, frame: pd.DataFrame, loaded: Loaded, variables: list[Variable]
) -> None:
    """The legacy data card draft and the dictionary rows code can fill. A model fills the rest."""
    gaps = [*loaded.gaps, *repeat_gaps(variables)]
    card = build_card(loaded, variables, ctx.settings, ctx.params, gaps, len(frame))
    card.access.append(
        AccessRecord(actor="code", what="data checks and missingness patterns", rows="all")
    )
    put(ws, "data_card", card, Actor.code)
    put(ws, "dictionary", [_row(v) for v in variables], Actor.code)
    put(ws, "plan_requirements", [], Actor.code)
    put(ws, "data_checks", {"checks": [], "runs": {}}, Actor.code)
    same = frame_hash(tables.read_table(ctx, PRIMARY))
    recipe = {
        "steps": [],
        "hash": same,
        "replayed_hash": same,
        "steps_digest": digest([]),
        "rows": len(frame),
    }
    put(ws, "cleaning_recipe", recipe, Actor.code)


def prelude_table_model(ctx: RunContext, ws: Workspace) -> None:
    """The tables and the candidate keys of each source; no join is made."""
    identifiers = ws.get("identifiers") or {}
    entries, keys = [], []
    for source in sources_of(ws):
        frame = tables.read_table(ctx, source["id"])
        entries.append(
            {"source_id": source["id"], "rows": len(frame), "columns": len(frame.columns)}
        )
        for column in identifiers.get(source["id"], []):
            keys.append({"source_id": source["id"], "column": column, **key_report(frame, column)})
    put(ws, "table_model", {"tables": entries, "keys": keys, "joins": []}, Actor.code)


def _text_variants(frame: pd.DataFrame) -> list[dict]:
    """Text columns whose cells change under ``normalise_text``: curly quotes, odd spaces."""
    found = []
    for column in frame.columns:
        series = frame[column]
        if not (pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series)):
            continue
        texts = series.dropna()
        texts = texts[texts.map(lambda v: isinstance(v, str))]
        changed = {v for v in texts.unique() if normalise_text(v) != v}
        if changed:
            found.append(
                {
                    "id": f"text:{column}",
                    "kind": "text_variants",
                    "columns": [str(column)],
                    "counts": {"n_changed": int(texts.isin(changed).sum())},
                    "source": "code",
                }
            )
    return found


def _typed(frame: pd.DataFrame, ws: Workspace) -> pd.DataFrame:
    """A copy whose numeric columns (by the profile) are numbers, so that a column of numbers is
    never taken for a grouping column."""
    typed = frame.copy()
    for v in (ws.get("data_card") or {}).get("variables", []):
        if v["type"] == "numeric":
            typed[v["name"]] = pd.to_numeric(typed[v["name"]], errors="coerce")
    return typed


def prelude_anomalies(ctx: RunContext, ws: Workspace) -> None:
    """Skip-logic and other structured missingness, and text that differs only in spelling of
    quotes and spaces, in the primary table. Later checks add their own."""
    frame = tables.read_table(ctx, PRIMARY)
    s = ctx.settings
    patterns = missingness_patterns(
        _typed(frame, ws), s.missing_pattern_high, s.missing_pattern_low, s.min_cell, s.max_levels
    )
    found = [
        {
            "id": f"missing:{p['column']}:by:{p['by']}",
            "kind": p["kind"],
            "columns": [p["column"], p["by"]],
            "counts": {"n_missing": int(frame[p["column"]].isna().sum())},
            "levels": p["levels"],
            "source": "code",
        }
        for p in patterns
    ]
    put(ws, "anomalies", [], Actor.code)
    put_anomalies(ws, found + _text_variants(frame))


def prelude_harmonisation(ctx: RunContext, ws: Workspace) -> None:
    """With a validation source: the column names of both tables and those they share. Pairs come
    from the agent, who can pair columns that carry different names."""
    validation = [s["id"] for s in sources_of(ws) if s["role"] == "validation"]
    if not validation:
        return
    primary = tables.read_table(ctx, PRIMARY)
    other = tables.read_table(ctx, validation[0])
    put(
        ws,
        "harmonisation",
        {
            "source_id": validation[0],
            "same_name": same_name_pairs(primary, other),
            "validation_columns": [str(c) for c in other.columns],
            "pairs": [],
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


PRELUDE = [
    prelude_intent,
    prelude_sources,
    prelude_profile,
    prelude_table_model,
    prelude_anomalies,
    prelude_harmonisation,
]
