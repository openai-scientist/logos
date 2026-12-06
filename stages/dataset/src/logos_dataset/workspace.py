"""Typed reads of the workspace objects of a run, and the one way to write them.

The objects: ``intent``, ``limits``, ``sources``, ``columns``, ``identifiers``, ``profile``,
``table_model``, ``anomalies``, ``data_card``, ``dictionary``, ``source_attributes``,
``repeated_units``, ``data_checks``, ``check_waivers``, ``cleaning_recipe``, ``plan_requirements``,
``questions``, ``question_map``, ``population_answer``, ``sensitive``, ``survey_design``,
``outcome``, ``leakage``, ``split``, ``pair_complete``, ``harmonisation``, ``fitness``,
``findings``, ``skipped_checks``, ``documents`` and ``public_data``. Every value
is JSON-able aggregates; no row of a table is ever in one."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from typing import Any

from logos_contract.artifacts.dataset import NUMERIC_MEASURES
from logos_contract.disclosure import binary_ones_small, is_small, zero_count_shown
from logos_contract.handoff_dataset import Finding
from logos_engine.ask_text import AGENT_TEXT_ROOM, ASK_MAX_CHARS, citable_ids, with_background
from logos_engine.harness import Actor, Workspace
from logos_tables.quality import names_small, suppress_counts, suppress_together
from logos_tables.screening.model import NOT_ROWS

from logos_dataset import ledger, live_events
from logos_dataset.jsonsafe import to_jsonable
from logos_dataset.settings import DatasetSettings

PRIMARY = "primary"

ROLES = ("key", "exposure", "outcome", "covariate", "filter", "other")
MARKS = ("file", "codebook", "code", "model", "researcher", ledger.EARLIER_RUN_MARK)
TIME_AXES = ("before", "concurrent", "after", "unknown")
REQUIREMENT_KINDS = ("population", "exposure", "outcome", "covariate")
COVERAGES = ("exact", "proxy", "derived", "gap")
#: The start of the id of a rule between columns that code found in the table.
CROSS_PREFIX = "cross:"
#: The statements of the source attributes; each has a source mark.
ATTRIBUTE_KEYS = ("measurement", "design", "sampling", "larger_set", "represents")
LIMIT_FIELDS = tuple(DatasetSettings.model_fields)
#: The category of the finding each kind of anomaly becomes; any other kind is plausibility.
_ANOMALY_CATEGORY = {
    "missing": "completeness",
    "suspect_code": "conformance",
    "text_variants": "conformance",
    "outside_scope": "conformance",
    "measure_assumed": "conformance",
    "scale_outside": "conformance",
    "possible_pii": "conformance",
    "token_as_missing": "conformance",
    "duplicate_keys": "conformance",
}
#: The anomaly written from a finding of the check ``missing_model``: that finding is its record.
_FOUND_BY_SCREENING = "structured_missingness"


def put(ws: Workspace, name: str, value: Any, actor: Actor = Actor.agent, **given: Any) -> None:
    """Write a new version of ``name``; the value goes through ``to_jsonable``. ``given`` is the
    answer a write as the researcher rests on (``Workspace.put``). The decisions the
    write makes are recorded with it (``ledger``). The write and its records are one step: two
    writers on separate threads (the description of the columns, the researcher's answer) would
    otherwise interleave their records, and the published order would follow the timing."""
    with ws.exclusive():
        old = ws.get(name)
        ws.put(name, to_jsonable(value), actor, **given)
        ledger.after_put(ws, name, old, ws.get(name), actor)
    live_events.after_put(ws, name)


def limits_of(ws: Workspace) -> DatasetSettings:
    """The thresholds the prelude copied from the settings; a missing one has its default."""
    return DatasetSettings.model_validate(ws.get("limits") or {})


def sources_of(ws: Workspace) -> list[dict[str, Any]]:
    return list(ws.get("sources") or [])


def source_ids(ws: Workspace, role: str | None = None) -> list[str]:
    return [s["id"] for s in sources_of(ws) if role is None or s["role"] == role]


def columns_of(ws: Workspace, source_id: str = PRIMARY) -> list[str]:
    """The column names of a source, in file order."""
    return list((ws.get("columns") or {}).get(source_id, []))


def dictionary_of(ws: Workspace) -> list[dict[str, Any]]:
    return list(ws.get("dictionary") or [])


def row_of(ws: Workspace, column: str) -> dict[str, Any] | None:
    return next((r for r in dictionary_of(ws) if r["column"] == column), None)


def roles_of(ws: Workspace) -> dict[str, str]:
    return {r["column"]: r.get("role") or "other" for r in dictionary_of(ws)}


DESIGN_ROLES = ("weight", "cluster", "strata")
#: The profile flag that makes a column a candidate for each design role.
DESIGN_FLAGS = {
    "possible_weight": "weight",
    "possible_cluster": "cluster",
    "possible_strata": "strata",
}


def survey_answers(ws: Workspace) -> dict[str, str]:
    """What the researcher said each column is: a design role, or ``none``. No answer, no entry."""
    return dict((ws.get("survey_design") or {}).get("answers", {}))


def survey_design(ws: Workspace) -> dict[str, str]:
    """The survey design the researcher's answers describe: role -> column."""
    return {role: c for c, role in survey_answers(ws).items() if role in DESIGN_ROLES}


def anomalies_of(ws: Workspace) -> list[dict[str, Any]]:
    return list(ws.get("anomalies") or [])


def _anomaly_finding(anomaly: dict[str, Any]) -> Finding:
    kind = anomaly["kind"]
    return Finding(
        id=anomaly["id"],
        check_id=kind,
        category=_ANOMALY_CATEGORY.get(kind, "plausibility"),
        columns=anomaly.get("columns") or [],
        counts=anomaly.get("counts") or {},
        text=anomaly.get("text") or "",
        levels=[str(level) for level in anomaly.get("levels") or []],
        cut=anomaly.get("cut"),
    )


def put_anomalies(
    ws: Workspace,
    found: list[dict[str, Any]],
    drop_prefix: str = "",
    actor: Actor = Actor.code,
    **given: Any,
) -> None:
    """Replace the anomalies whose id starts with ``drop_prefix`` by ``found``; others stay. Each
    becomes a finding of the same id, in the same replacement. ``given`` is the answer of
    ``Workspace.put`` for a write as the researcher."""
    with ws.exclusive():
        kept = [
            a for a in anomalies_of(ws) if not (drop_prefix and a["id"].startswith(drop_prefix))
        ]
        by_id = {a["id"]: a for a in kept}
        by_id.update({a["id"]: a for a in found})
        put(ws, "anomalies", list(by_id.values()), actor, **given)
        findings = [_anomaly_finding(a) for a in found if a["kind"] != _FOUND_BY_SCREENING]
        put_findings(ws, findings, drop_prefix)


def findings_of(ws: Workspace) -> list[dict[str, Any]]:
    return list(ws.get("findings") or [])


def put_findings(ws: Workspace, found: Sequence[Finding], drop_prefix: str = "") -> None:
    """The one way to record findings: replace those whose id starts with ``drop_prefix`` by
    ``found``, others stay. A count of rows between 1 and ``min_cell - 1`` is stored as None, as
    is a count that gives one back by subtraction; a count of levels or patterns says nothing
    about how few rows there are and stays."""
    min_cell = limits_of(ws).min_cell
    with ws.exclusive():
        by_id = {
            f["id"]: f
            for f in findings_of(ws)
            if not (drop_prefix and f["id"].startswith(drop_prefix))
        }
        for finding in found:
            rows = {k: v for k, v in finding.counts.items() if k not in NOT_ROWS}
            counts = {**finding.counts, **suppress_together(rows, min_cell)}
            by_id[finding.id] = finding.model_copy(update={"counts": counts}).model_dump(
                mode="json"
            )
        put(ws, "findings", list(by_id.values()), Actor.code)


def row_counts_shown(
    n_valid: int | None, n_missing: int | None, min_cell: int
) -> dict[str, int | None]:
    """The filled and the empty rows of a column as a model or a reader sees them: when either is
    between 1 and ``min_cell - 1`` both are None, because the one left gives the other away."""
    counts = {"n_valid": n_valid, "n_missing": n_missing}
    return dict.fromkeys(counts) if None in suppress_counts(counts, min_cell).values() else counts


def _as_stored(ws: Workspace, stored: Any) -> Any:
    return stored


def _anomalies_shown(ws: Workspace, stored: list[dict[str, Any]]) -> list[dict[str, Any]]:
    min_cell = limits_of(ws).min_cell
    return [
        {**a, "counts": suppress_together(a["counts"], min_cell)} if a.get("counts") else a
        for a in stored
    ]


def _checks_shown(ws: Workspace, stored: dict[str, Any]) -> dict[str, Any]:
    min_cell = limits_of(ws).min_cell
    runs = {key: suppress_together(run, min_cell) for key, run in stored["runs"].items()}
    return {**stored, "runs": runs}


def variable_shown(variable: dict[str, Any], min_cell: int) -> dict[str, Any]:
    """A card entry as a model or a reader sees it. The lowest and highest value of an identifier
    are one row each. When the filled and the empty rows are withheld, so is the count of the
    largest level: the levels would otherwise add up to the filled rows again."""
    summary = variable["summary"]
    counts = row_counts_shown(summary.get("n_valid"), summary.get("n_missing"), min_cell)
    extremes = {"min": None, "max": None} if variable.get("kind") == "identifier" else {}
    # a zero count is shown with the rows it is counted over, or not at all: the file's own count
    # of the profile is code's, and two scopes of one count would give a small difference back
    zeros = zero_count_shown(summary.get("n_zero"), summary.get("n_zero_of"), min_cell)
    held = {k: v for k, v in summary.items() if k not in ("n_zero", "n_zero_of")}
    of = summary.get("n_zero_of")
    scope = {} if zeros is None and of is None else {"n_zero": zeros, "n_zero_of": of}
    shown = {**variable, "summary": {**held, **counts, **extremes, **scope}}
    known = [v for v in variable.get("values") or [] if v.get("count") is not None]
    if known and counts["n_valid"] is None and summary.get("n_valid") is not None:
        largest = max(known, key=lambda v: v["count"])
        shown["values"] = [{**v, "count": None} if v is largest else v for v in variable["values"]]
    return shown


def card_shown(ws: Workspace, stored: dict[str, Any]) -> dict[str, Any]:
    """A data card as a model or a reader of the published card sees it: the statistics, the zero
    count and the rows of each level of a column read in the exploration rows, none while the rows
    are not split (the file's own hold the values of the confirmation rows, which nothing before
    the Lock may read), with the scope said."""
    min_cell = limits_of(ws).min_cell
    held = zero_counts_of(ws)
    why = statistics_scope(ws)
    return {
        **stored,
        "variables": [
            variable_shown(
                _exploration_view(v, held.get(v["name"]), bool(held), min_cell, why), min_cell
            )
            for v in stored["variables"]
        ],
    }


ZERO_COUNTS = "zero_counts"
#: The value statistics of a numeric column that a card shows.
STATISTICS = ("mean", "sd", "min", "p25", "median", "p75", "max")
NOT_SPLIT = "not read: the rows are not split yet"
NOT_READ_YET = "not read: the exploration rows are not read for the stored mask yet"
NOT_READ_BACK = "not read: the read of the exploration rows was withheld or refused"
NOT_COUNTED = "not read: the exploration read holds no count of this column"
EXPLORATION = "exploration rows"


def statistics_scope(ws: Workspace) -> str:
    """Where the statistics of a card were read, or why they were not read."""
    key = zero_key(ws)
    if key is None:
        return NOT_SPLIT
    held = ws.get(ZERO_COUNTS) or {}
    if held.get("key") != key:
        return NOT_READ_YET
    return EXPLORATION if held.get("columns") else NOT_READ_BACK


def _file_missing(variable: dict[str, Any]) -> int:
    """The empty cells of the whole file; the card's count, which may be withheld as a small one."""
    return int((variable.get("summary") or {}).get("n_missing") or 0)


def _exploration_view(
    variable: dict[str, Any],
    counted: dict[str, Any] | None,
    split: bool,
    min_cell: int,
    why: str = NOT_SPLIT,
) -> dict[str, Any]:
    """``variable`` with what the exploration rows hold of its values in place of the file's."""
    counted = counted or {}
    stats = counted.get("statistics") or {}
    levels = counted.get("levels") or {}
    summary = {**variable["summary"], **{k: stats.get(k) for k in STATISTICS}}
    summary |= {"n_zero": counted.get("n_zero"), "n_zero_of": counted.get("n_of")}
    # the filled cells of the exploration rows give back their empty cells against the rows the
    # split states, so few empty cells withhold the count and the largest level
    # (an entry that does not say how many are empty is unknown, and withholds as well)
    empty = counted.get("missing")
    elsewhere = None if empty is None else _file_missing(variable) - empty
    few_empty = empty is None or is_small(empty, min_cell) or is_small(elsewhere, min_cell)
    if few_empty:
        summary |= {"n_zero": None, "n_zero_of": None}
    if binary_ones_small(
        summary.get("mean"),
        summary.get("min"),
        summary.get("max"),
        counted.get("n_of"),
        min_cell,
        counted.get("distinct"),
    ):  # the mean of a two-valued column times its cells is the cells that hold one value
        summary |= {"mean": None, "sd": None}
    if variable.get("type") == "numeric":
        summary["statistics_scope"] = (
            EXPLORATION if counted else (why if why != EXPLORATION else NOT_COUNTED)
        )
    shown = {**variable, "summary": summary}
    if "values" in variable:
        rows = {x["value"]: levels.get(x["value"]) if split else None for x in variable["values"]}
        # (when the card's own counts are withheld, ``variable_shown`` hides the largest level)
        held_back = (
            row_counts_shown(
                variable["summary"].get("n_valid"), variable["summary"].get("n_missing"), min_cell
            )["n_valid"]
            is None
        )
        if few_empty and not held_back and any(rows.values()):
            rows[max((k for k in rows if rows[k] is not None), key=lambda k: rows[k])] = None
        shown["values"] = [{**x, "count": rows[x["value"]]} for x in variable["values"]]
    return shown


def with_exploration_statistics(ws: Workspace, variable: dict[str, Any]) -> dict[str, Any]:
    """``variable`` with the value statistics of its column read in the exploration rows."""
    held = zero_counts_of(ws)
    return _exploration_view(
        variable,
        held.get(variable["name"]),
        bool(held),
        limits_of(ws).min_cell,
        statistics_scope(ws),
    )


def zero_key(ws: Workspace) -> str | None:
    """What the zero counts depend on: the digest of the stored mask they are counted on and the
    recipe that cleans the table; None while the split has no stored mask."""
    split = ws.get("split") or {}
    mask = split.get("mask_digest")
    if not mask or not split.get("fractions"):
        return None
    steps = (ws.get("cleaning_recipe") or {}).get("steps", [])
    return hashlib.sha256(
        json.dumps([mask, steps], sort_keys=True, default=str).encode()
    ).hexdigest()


def zero_counts_of(ws: Workspace) -> dict[str, dict[str, Any]]:
    """The cells equal to 0 of the numeric columns, and the filled cells, in the exploration rows of
    the stored split on the table the recipe leaves, by column; nothing when they were counted for
    another split or recipe. Code alone holds them: a view shows them through ``card_shown``."""
    held, key = ws.get(ZERO_COUNTS), zero_key(ws)
    return (
        (held or {}).get("columns", {})
        if key is not None and (held or {}).get("key") == key
        else {}
    )


#: A split whose counts would name few rows keeps its kind, fractions and reason.
_SPLIT_COUNTS_WITHHELD: dict[str, Any] = {"n_complete": None, "sizes": {}, "parts": {}}


#: What the two counts of a split count. ``parts`` is the realised draw over every row of the
#: table, complete or not; ``sizes`` is the planned share of the rows complete on every column of
#: the question, so the two differ by the rows with a missing cell and by the rounding of the draw.
_SPLIT_COUNTED: dict[str, Any] = {
    "parts": {"counts": "rows drawn into each part", "among": "n_rows"},
    "sizes": {"counts": "planned share, rounded", "among": "n_complete"},
}


def published_split(split: dict[str, Any], min_cell: int) -> dict[str, Any]:
    """The split as the snapshot publishes it: the counts go when one of them is small. The parts
    stay exact otherwise, because execution and the recomputation compare them with the rows the
    draw gives, even when the rows that are not complete are few."""
    counted = [
        split.get("n_complete"),
        *(split.get("sizes") or {}).values(),
        *(split.get("parts") or {}).values(),
    ]
    small = any(n and 0 < n < min_cell for n in counted)
    shown = {**split, **_SPLIT_COUNTS_WITHHELD} if small else split
    return {**shown, "counted": _SPLIT_COUNTED} if split.get("parts") else shown


def _split_shown(ws: Workspace, stored: dict[str, Any]) -> dict[str, Any]:
    """The split a model reads: no reader computes with it here, so the counts also go when the
    rows that are not complete are few."""
    min_cell = limits_of(ws).min_cell
    complete, rows = stored.get("n_complete"), stored.get("n_rows")
    if complete is not None and rows is not None and names_small(complete, rows, min_cell):
        return {**stored, **_SPLIT_COUNTS_WITHHELD}
    return published_split(stored, min_cell)


def _without_row_counts(units: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Repeating columns with their number of units: the filled rows they also hold are the card's
    counts again, and nothing a model does reads them."""
    return [{k: v for k, v in unit.items() if k != "n_rows"} for unit in units]


def _units_shown(ws: Workspace, stored: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return _without_row_counts(stored)


def _share_shown(dimension: dict[str, Any], rows: int, min_cell: int) -> dict[str, Any]:
    """A quality share, or its reason: a share times the rows it is of gives the count back."""
    value = dimension.get("value")
    whole = dimension.get("checked") or rows
    if value is None or not names_small(round(value * whole), whole, min_cell):
        return dimension
    return {"value": None, "reason": f"withheld: it would show a count under {min_cell}"}


DUPLICATE_ROWS_MEANS = (
    "duplicate_rows is how many rows repeat another row's pattern in the columns that are not "
    "identifiers, beyond what a shuffle of each column on its own gives by chance. It is an index "
    "of shared patterns, not a count of identical records or of one record entered twice: rows "
    "with different identifiers can all be counted."
)


def _quality_shown(quality: dict[str, Any], min_cell: int) -> dict[str, Any]:
    rows = quality.get("rows") or 0
    columns = {
        name: {dim: _share_shown(value, rows, min_cell) for dim, value in dims.items()}
        for name, dims in quality["columns"].items()
    }
    duplicates = quality.get("duplicate_rows") or 0
    return {
        **quality,
        "columns": columns,
        "duplicate_rows": None if names_small(duplicates, rows, min_cell) else duplicates,
        "duplicate_rows_means": DUPLICATE_ROWS_MEANS,
        **(
            {"unit_candidates": _without_row_counts(quality["unit_candidates"])}
            if "unit_candidates" in quality
            else {}
        ),
    }


def _profile_shown(ws: Workspace, stored: dict[str, Any]) -> dict[str, Any]:
    min_cell = limits_of(ws).min_cell
    return {source: _quality_shown(quality, min_cell) for source, quality in stored.items()}


def join_shown(ws: Workspace, join: dict[str, Any]) -> dict[str, Any]:
    """A join as an agent sees it: a match rate is the orphan rows again, so it goes with them."""
    min_cell = limits_of(ws).min_cell
    orphans = {k: join.get(k) for k in ("orphans_left", "orphans_right")}
    shown = suppress_counts(orphans, min_cell)
    rows = next((s["rows"] for s in sources_of(ws) if s["id"] == join.get("left")), 0)
    left = join.get("orphans_left")
    named = left is not None and names_small(left, rows, min_cell)
    gone = named or any(shown[k] is None and orphans[k] is not None for k in orphans)
    return {
        **join,
        **shown,
        **({"orphans_left": None} if named else {}),
        **({"match_rate": None} if gone else {}),
    }


def _table_model_shown(ws: Workspace, stored: dict[str, Any]) -> dict[str, Any]:
    min_cell = limits_of(ws).min_cell
    rows = {t["source_id"]: t["rows"] for t in stored.get("tables", [])}
    keys = [
        {**k, "missing": None}
        if names_small(k.get("missing") or 0, rows.get(k["source_id"], 0), min_cell)
        else k
        for k in stored.get("keys", [])
    ]
    return {**stored, "keys": keys, "joins": [join_shown(ws, j) for j in stored.get("joins", [])]}


#: Objects a model reads as they are stored: names, rules, text and shares of levels.
_AS_STORED = (
    "intent",
    "limits",
    "sources",
    "columns",
    "identifiers",
    "dictionary",
    "source_attributes",
    "check_waivers",
    "cleaning_recipe",
    "plan_requirements",
    "questions",
    "question_map",
    "gap_readings",
    "gap_tests",
    "method_notes",
    "label_groups",
    "question_variants",
    "population_answer",
    "sensitive",
    "survey_design",
    "provenance",
    "data_source",
    "outcome",
    "leakage",
    "harmonisation",
    "fitness",
    "findings",
    "skipped_checks",
    "public_data",
    "research_leads",
)
#: The one owner of what a model reads of the workspace, for ``read_object``, a repair task and the
#: Data Auditor alike. An object with no entry cannot be read: ``pair_complete`` holds true counts
#: for code alone, and ``documents`` is read through ``read_document``.
AGENT_VIEWS = {
    **dict.fromkeys(_AS_STORED, _as_stored),
    "anomalies": _anomalies_shown,
    "data_checks": _checks_shown,
    "data_card": card_shown,
    "split": _split_shown,
    "profile": _profile_shown,
    "repeated_units": _units_shown,
    "table_model": _table_model_shown,
}


def shown_to_a_model(ws: Workspace, name: str) -> Any:
    """What a model that reads object ``name`` is shown; None before it is written."""
    stored = ws.get(name)
    return None if stored is None else AGENT_VIEWS[name](ws, stored)


def is_exploring(ws: Workspace) -> bool:
    return bool((ws.get("intent") or {}).get("exploring"))


def seeks_research_question(ws: Workspace) -> bool:
    """Whether the brief leaves room for candidate questions, separate from the split policy."""
    return is_exploring(ws) or (ws.get("question_reading") or {}).get("input_kind") == "goal"


def question_rows(ws: Workspace) -> list[dict[str, Any]]:
    return list(ws.get("question_map") or [])


def question_columns(ws: Workspace) -> list[str]:
    """Columns the question map names, in order of first mention."""
    return list(dict.fromkeys(r["column"] for r in question_rows(ws) if r.get("column")))


def scope_columns(ws: Workspace) -> list[str]:
    """The columns the validity checks and the stated limits cover: the question's columns, or,
    while an open case has no question map, every column of the table that is not a key, which
    holds the working outcome. It tells what to judge, never which rows are drawn: the split reads
    ``question_columns`` and the working outcome alone."""
    asked = question_columns(ws)
    if asked or not is_exploring(ws):
        return asked
    roles = roles_of(ws)
    variables = (ws.get("data_card") or {}).get("variables") or []
    return [v["name"] for v in variables if roles.get(v["name"]) != "key"]


#: The gap told when a suspect code is held by too few rows to name it.
SUSPECT_GAP = (
    "{column}: a value far from the rest of the column may be a code for a missing or invalid "
    "answer; too few rows hold it for it to be named"
)
#: The anomalies that are a doubt about values, which stay in the table: one on a column of the
#: question is decided by the agent (``undecided_on_question``).
DOUBTS_ON_VALUES = ("suspect_code", "extreme_values")
LEAVE_AS_IS = "leave_as_is"


#: The kind of the researcher's answer about a suspect code, and what it can say: read the value as
#: missing, or keep it as a real value.
CODE_KIND = "suspect_code"
NAMED_SUSPECT_CODES = "named_suspect_codes"
CODE_MISSING = "missing"
CODE_KEEP = "keep"


def code_answers(ws: Workspace) -> dict[str, str]:
    """What the researcher said about each suspect code, by the id of its anomaly: ``missing`` or
    ``keep``; the last answer wins."""
    held = (ws.get("confirmations") or {}).get("answers") or []
    said = {
        (a["column"], str(value)): status
        for a in held
        if a["kind"] == CODE_KIND
        for value, status in (a["answer"].get("values") or {}).items()
    }
    return {
        a["id"]: said[(a["columns"][0], str(a["value"]))]
        for a in anomalies_of(ws)
        if a["kind"] == CODE_KIND and (a["columns"][0], str(a["value"])) in said
    }


def left_as_is(ws: Workspace) -> set[str]:
    """The anomalies the agent chose to leave as they are, with a reason. A suspect code the
    researcher reads as missing is not left: their answer settles it, whatever was said before."""
    read_missing = {i for i, status in code_answers(ws).items() if status == CODE_MISSING}
    return {
        str(w["cites"])
        for w in ws.get("check_waivers") or []
        if w.get("kind") == LEAVE_AS_IS
        and w.get("cites")
        and str(w.get("reason", "")).strip()
        and str(w["cites"]) not in read_missing
    }


def undecided_on_question(ws: Workspace, answered: set[str]) -> list[dict[str, Any]]:
    """The doubts about values on a column of the question that no recipe step, plan requirement,
    failing check on the column or stated limit answers: the agent decides each before the
    validity outcome is met."""
    asked = set(scope_columns(ws))
    found = anomalies_of(ws)
    kept = {i for i, status in code_answers(ws).items() if status == CODE_KEEP}
    decided = answered | left_as_is(ws) | kept
    checked = {c for a in found if str(a["id"]).startswith("check:") for c in a.get("columns", [])}
    return [
        a
        for a in found
        if a["kind"] in DOUBTS_ON_VALUES
        and a["id"] not in decided
        and (asked & set(a.get("columns") or [])) - checked
    ]


def stated_limits(ws: Workspace) -> list[str]:
    """The limits the agent states for the question's columns: an anomaly left as it is, with its
    reason, and a suspect code held by too few rows to name, which stays a gap and a limit."""
    by_id = {a["id"]: a for a in anomalies_of(ws)}
    left = left_as_is(ws)
    limits = [
        f"{by_id[w['cites']]['text']}; left as it is: {str(w['reason']).strip()}"
        for w in ws.get("check_waivers") or []
        if w.get("kind") == LEAVE_AS_IS
        and w.get("cites") in by_id
        and str(w.get("reason", "")).strip()
        and w["cites"] in left
    ]
    gaps = (ws.get("data_card") or {}).get("gaps") or []
    limits += [g for c in scope_columns(ws) if (g := SUSPECT_GAP.format(column=c)) in gaps]
    suspected = _zero_code_columns(ws.get(NAMED_SUSPECT_CODES) or [])
    return (
        limits
        + [
            (ZEROS_NOT_KNOWN if c in _zeros_not_known(ws) else ZEROS_RAISED).format(column=c)
            for c in zeros_raised(ws)
        ]
        + [
            (ZEROS_SUSPECTED if c in suspected else ZEROS_UNASSESSED).format(column=c)
            for c in zeros_unassessed(ws)
        ]
    )


ZEROS_UNASSESSED = (
    "{column}: the 0s of this column were not assessed: no reading of whether they are real values "
    "or stand for a measure nobody took is recorded"
)
ZEROS_RAISED = (
    "{column}: whether the 0s of this column are real values or stand for a measure nobody took "
    "was put to the researcher and is not answered; the 0s stay in the table, read both ways"
)
ZEROS_NOT_KNOWN = (
    "{column}: whether the 0s of this column are real values or stand for a measure nobody took "
    "was put to the researcher, who said it is not known; the 0s stay in the table, read both ways"
)
ZEROS_SUSPECTED = (
    "{column}: the agent flagged 0 as a possible missing code; its meaning remains unknown and "
    "the values stay in the table."
)


def _zeros_read(ws: Workspace) -> set[str]:
    """The columns whose 0s a researcher's answer or the agent's reason for leaving them settles."""
    answers = (ws.get("confirmations") or {}).get("answers") or []
    read = {a["column"] for a in answers if a["kind"] == "outcome_floor"}
    read |= {
        a["column"]
        for a in answers
        if a["kind"] == CODE_KIND and "0" in {str(v) for v in a["answer"].get("values") or {}}
    }
    left = left_as_is(ws)
    read.update(
        a["columns"][0]
        for a in anomalies_of(ws)
        if a["kind"] == CODE_KIND and a["id"] in left and str(a["value"]) == "0"
    )
    return read


def _zeros_asked(ws: Workspace) -> set[str]:
    """The columns whose 0 was put to the researcher as a suspect code."""
    return _zero_code_columns((ws.get("confirmations") or {}).get("asked") or [])


def _zeros_not_known(ws: Workspace) -> set[str]:
    """The columns whose 0 the researcher answered "not known"."""
    return _zero_code_columns((ws.get("confirmations") or {}).get("not_known") or [])


def _zero_code_columns(keys: list[str]) -> set[str]:
    return {
        column
        for key in keys
        if key.startswith(f"{CODE_KIND}:")
        for column, _, value in [key.removeprefix(f"{CODE_KIND}:").rpartition(":")]
        if value == "0"
    }


def zeros_raised(ws: Workspace) -> list[str]:
    """Columns whose 0 was put to the researcher and has no answer yet: the question is open, not
    missing."""
    asked = _zeros_asked(ws)
    return [c for c in zeros_unread(ws) if c in asked]


def zeros_unassessed(ws: Workspace) -> list[str]:
    """Measured columns with disclosed exploration zeros and no reading of them, and whose 0 was not
    put to the researcher. An open case has no fixed pair, so carry this limit for any measured
    column in the table."""
    asked = _zeros_asked(ws)
    return [c for c in zeros_unread(ws) if c not in asked]


def zeros_unread(ws: Workspace) -> list[str]:
    """Measured columns with disclosed exploration zeros that no answer or reason has read."""
    read = _zeros_read(ws)
    min_cell = limits_of(ws).min_cell
    held = zero_counts_of(ws)
    variables = {v["name"]: v for v in (ws.get("data_card") or {}).get("variables", [])}
    columns = variables if is_exploring(ws) else complete_columns(ws)
    roles = roles_of(ws)

    def measured(column: str) -> bool:
        # a 0/1 flag or a nominal code holds 0 as one of its labels, not as a value to doubt
        found = variables.get(column) or {}
        distinct = (found.get("summary") or {}).get("n_distinct")
        return found.get("measure") in NUMERIC_MEASURES and (distinct or 0) > 2

    return [
        c
        for c in columns
        if roles.get(c) != "key"
        and c not in read
        and measured(c)
        and (
            zero_count_shown(
                (held.get(c) or {}).get("n_zero"), (held.get(c) or {}).get("n_of"), min_cell
            )
            or 0
        )
        > 0
    ]


def complete_columns(ws: Workspace) -> list[str]:
    """The question columns a row must fill to count as complete. A column that only says who the
    question is about is left out: a blank there says nothing of the answer."""
    measured = {r["column"] for r in question_rows(ws) if r["kind"] != "population"}
    return [c for c in question_columns(ws) if c in measured]


def population_counts(ws: Workspace, row: dict[str, Any]) -> dict[str, Any]:
    """What code counted for a question row that says who the question is about by its levels: the
    rows holding them, those complete on the question, and the rows of the table. Nothing for any
    other row. A count that would name few rows is None."""
    counted = ws.get("pair_complete") or {}
    found = (counted.get("population") or {}).get(row.get("column"))
    if row.get("kind") != "population" or not row.get("levels") or found is None:
        return {}
    return {
        "n_population": found["rows"],
        "n_population_complete": found["complete"],
        "n_table": counted.get("rows"),
    }


def outcome_column(ws: Workspace) -> str | None:
    return (ws.get("outcome") or {}).get("column")


def declared_outcomes(
    ws: Workspace, source_id: str = PRIMARY, *, working: bool = True
) -> list[str]:
    """The outcome columns of the run that the table of ``source_id`` has: the outcome
    requirements of the question map, then the outcome in force (the researcher's, or in an open
    case the agent's working outcome). With ``working`` false, the map's requirements alone."""
    present = set(columns_of(ws, source_id))
    found = [r["column"] for r in question_rows(ws) if r["kind"] == "outcome" and r["column"]]
    chosen = outcome_column(ws) if working else None
    return [c for c in dict.fromkeys([*found, chosen]) if c in present]


def explored_columns(ws: Workspace) -> list[str]:
    """The columns an open case has worked on: the working outcome and the targets and columns of
    the leads the agent recorded. It is the question's columns when there is a map. What asks the
    researcher or demands a record of the agent for each column uses this, not every column."""
    asked = question_columns(ws)
    if asked or not is_exploring(ws):
        return asked
    found = [outcome_column(ws)]
    for lead in current_leads(ws):
        found += [lead.get("target"), lead.get("column"), *(lead.get("given") or [])]
    return [c for c in dict.fromkeys(found) if c]


def current_leads(ws: Workspace) -> list[dict[str, Any]]:
    """Leads that still describe the split and recipe the snapshot will carry."""
    mask = (ws.get("split") or {}).get("mask_digest")
    recipe = (ws.get("cleaning_recipe") or {}).get("hash")
    return [
        lead
        for lead in ws.get("research_leads") or []
        if lead.get("mask_digest", mask) == mask and lead.get("recipe_hash", recipe) == recipe
    ]


def question_outcomes(ws: Workspace, source_id: str = PRIMARY) -> list[str]:
    """The outcome columns of the question: the map's, and in a closed case the one the researcher
    approved. An open case has no question yet: its working outcome is the agent's, read on the
    exploration rows, and no gate holds it back."""
    return declared_outcomes(ws, source_id, working=not is_exploring(ws))


def agent_question(said: str, block: str) -> str:
    """The question the agent wrote with the facts code holds after it: both are shown when they
    fit the gate, else the facts go after the background line, which the record keeps whole."""
    room = ASK_MAX_CHARS - AGENT_TEXT_ROOM
    joined = f"{said}\n\n{block}"
    return joined if len(joined) <= room else with_background(said, block)


def agent_words(ws: Workspace, said: str, block: str = "") -> dict[str, Any]:
    """The arguments of ``ctx.ask`` for a question the agent wrote: it goes to the gate as written,
    and every number in it must be a value of the workspace or of ``block``, the facts code adds
    after the agent's words, or sit in a sentence that cites a source of the run (S1). Nothing for
    a question code wrote."""
    if not said:
        return {}
    held = [json.dumps(ws.get(n), ensure_ascii=False, default=str) for n in ws.names()]
    return {"held": [*held, block], "as_written": True, "cite_ids": citable_ids(ws)}


def short_list(names: list[str], shown: int = 6) -> str:
    """Names for a reason text: the first few, then how many are left."""
    head = ", ".join(names[:shown])
    return head + (f" and {len(names) - shown} more" if len(names) > shown else "")
