"""The contract items of the engine: one check per item, each over the workspace only.

A check never reads a table or a setting. It compares what the tools stored with what the rest of
the workspace implies, so a value that went stale after another change reads as red. An item that
does not apply to the run passes on its own."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable
from typing import Any

from logos_contract.artifacts.dataset import NUMERIC_MEASURES
from logos_contract.handoff import Fitness
from logos_engine.harness import CheckResult, Workspace
from logos_tables.checks import compile_dictionary
from logos_tables.quality import disclosure_violations
from logos_tables.recipe import RecipeStep

from logos_dataset import describe, population, sample
from logos_dataset.card import listed_levels
from logos_dataset.case import earlier_outcome_of
from logos_dataset.data.pair_fitness import NON_PROBABILITY
from logos_dataset.data.recipe import recipe_refusal
from logos_dataset.derived import (
    CODE_ORIGIN,
    decide,
    digest,
    split_inputs,
    stale_steps,
    verdict,
    wide_failures,
)
from logos_dataset.handoff import build_data_card, build_data_card_markdown, build_snapshot
from logos_dataset.tools.cleaning import AnswerWordArgs, RequirementArgs
from logos_dataset.tools.common import numeric_columns
from logos_dataset.tools.dictionary import DescribeArgs, undescribed
from logos_dataset.tools.fitness import AcceptArgs
from logos_dataset.tools.public import gap_labels, searched_gaps, searches
from logos_dataset.tools.question import outcome_refusal
from logos_dataset.words import open_words
from logos_dataset.workspace import (
    COVERAGES,
    MARKS,
    PRIMARY,
    REQUIREMENT_KINDS,
    ROLES,
    TIME_AXES,
    anomalies_of,
    dictionary_of,
    is_exploring,
    limits_of,
    outcome_column,
    question_columns,
    question_rows,
    roles_of,
    short_list,
    source_ids,
    sources_of,
    undecided_on_question,
)

_SHA = re.compile(r"[a-f0-9]{64}")
_DIMENSIONS = ("completeness", "validity", "consistency", "uniqueness")
_RULE_FIELDS = ("min", "max", "levels", "unique")
_SHOWN_PROBLEMS = 3
#: How the agent corrects the rule of a check that fails on many rows, by where the check came
#: from; a rule the table itself suggested has no author to correct it, only the researcher.
_CORRECTED_BY = {
    "proposed": "correct its rule with replace_check, or ",
    "dictionary": "correct the rule of its dictionary row with set_dictionary_row, or ",
}


def _red(problems: list[str]) -> CheckResult:
    if not problems:
        return CheckResult(True)
    return CheckResult(False, "; ".join(problems[:_SHOWN_PROBLEMS]))


def _named(text: str, columns: list[str]) -> str | None:
    return f"{text}: {short_list(columns)}" if columns else None


def check_sources(ws: Workspace) -> CheckResult:
    found = sources_of(ws)
    if not found and not limits_of(ws).discover:
        return CheckResult(False, "the run has no dataset and public data search is off")
    if not found:
        return CheckResult(
            False,
            "the run has no dataset: search public data (search_public_data, reason no_dataset) "
            "and import an open candidate (import_public_dataset)",
        )
    problems: list[str] = []
    if [s["role"] for s in found].count("primary") != 1:
        problems.append("the run needs exactly one primary source")
    unhashed = [s["id"] for s in found if not _SHA.fullmatch(str(s.get("sha256", "")))]
    problems.append(_named("no file hash is recorded for", unhashed) or "")
    # A validation source is never joined and the Platform sends its file without a licence: its
    # missing licence is a gap of the data card (handoff.py), not an open item that would stop the
    # work on the primary.
    unlicensed = [
        s["id"]
        for s in found
        if s["role"] not in ("primary", "validation") and not s.get("licence")
    ]
    problems.append(_named("no licence is recorded for", unlicensed) or "")
    return _red([p for p in problems if p])


def check_table_model(ws: Workspace) -> CheckResult:
    model = ws.get("table_model")
    if model is None:
        return CheckResult(False, "the table model is not written")
    listed = {t["source_id"] for t in model.get("tables", [])}
    problems = [_named("no table is recorded for", [s for s in source_ids(ws) if s not in listed])]
    needed = ("cardinality", "match_rate", "orphans_left", "orphans_right")
    for join in model.get("joins", []):
        if any(join.get(k) is None for k in needed):
            problems.append(f"the join on {join.get('key')} lacks its cardinality or match rate")
    return _red([p for p in problems if p])


def check_profile_quality(ws: Workspace) -> CheckResult:
    profile = ws.get("profile") or {}
    problems: list[str] = []
    for source in sources_of(ws):
        quality = profile.get(source["id"])
        if quality is None:
            problems.append(f"no quality profile for {source['id']}")
            continue
        columns = quality.get("columns", {})
        if len(columns) != source["columns"] or "timeliness" not in quality:
            problems.append(f"the quality profile of {source['id']} does not cover every column")
        lacking = [n for n, dims in columns.items() if any(d not in dims for d in _DIMENSIONS)]
        problems.append(_named("a quality dimension is missing for", lacking) or "")
    return _red([p for p in problems if p])


def _key_report(ws: Workspace, column: str) -> dict[str, Any]:
    keys = (ws.get("table_model") or {}).get("keys", [])
    return next((k for k in keys if k["source_id"] == PRIMARY and k["column"] == column), {})


def check_dictionary(ws: Workspace) -> CheckResult:
    rows = dictionary_of(ws)
    primary = next((s for s in sources_of(ws) if s["id"] == PRIMARY), None)
    if not rows or primary is None or len(rows) != primary["columns"]:
        return CheckResult(False, "the dictionary does not list every column of the primary table")
    marks = lambda r, attr: r.get("source_marks", {}).get(attr) in MARKS  # noqa: E731
    numeric = numeric_columns(ws)
    no_unit = {
        (w["kind"], frozenset(w["columns"]))
        for w in ws.get("check_waivers") or []
        if str(w.get("reason", "")).strip()
    }
    problems = [
        _named(
            "no meaning for", [r["column"] for r in rows if not (r.get("meaning") or "").strip()]
        ),
        _named("no valid role for", [r["column"] for r in rows if r.get("role") not in ROLES]),
        _named(
            "no unit with a source mark (or record_no_rule no_unit) for the numeric columns",
            [
                r["column"]
                for r in rows
                if r["column"] in numeric
                and r.get("role") != "key"
                and not (
                    ((r.get("unit") or "").strip() and marks(r, "unit"))
                    or ("no_unit", frozenset([r["column"]])) in no_unit
                )
            ],
        ),
        _named(
            "no source mark for an attribute of",
            [
                r["column"]
                for r in rows
                if not all(marks(r, a) for a in ("meaning", "type", "role") if r.get(a))
                or (r.get("time_axis") and not marks(r, "time_axis"))
            ],
        ),
        _named(
            "no time axis (before, concurrent, after or unknown) for",
            [
                r["column"]
                for r in rows
                if r.get("role") != "key" and r.get("time_axis") not in TIME_AXES
            ],
        ),
        _named(
            "a rule has no source mark for",
            [
                r["column"]
                for r in rows
                if any(r.get(f) not in (None, [], False) for f in _RULE_FIELDS)
                and r.get("source_mark") not in MARKS
            ],
        ),
        _named(
            "the meaning was written by a model and the researcher has not confirmed it, for the "
            "key",
            [
                r["column"]
                for r in rows
                if r.get("role") == "key"
                and r.get("source_marks", {}).get("meaning") == "model"
                and not r.get("key_confirmed")
            ],
        ),
        _named(
            "row numbering cannot be a key across sources",
            [
                r["column"]
                for r in rows
                if r.get("role") == "key"
                and r.get("key_scope") == "across_sources"
                and _key_report(ws, r["column"]).get("row_sequence")
            ],
        ),
    ]
    return _red([p for p in problems if p])


def dictionary_call(ws: Workspace) -> tuple[str, DescribeArgs] | None:
    """The first description of the columns, before any agent task: one model call per batch of
    columns, in the order of the file. None once a model has described the card or when nothing is
    left to describe; the agent then corrects rows with set_dictionary_row."""
    if describe.ACCESS in (ws.get("data_card") or {}).get("access", []) or not undescribed(ws):
        return None
    return ("describe_columns", DescribeArgs())


def _answered(ws: Workspace) -> set[str]:
    """The anomalies a recipe step or a plan requirement answers."""
    steps = (ws.get("cleaning_recipe") or {}).get("steps", [])
    return {s["cites"] for s in steps} | {
        p["anomaly_id"] for p in ws.get("plan_requirements") or []
    }


def requirement_call(ws: Workspace) -> tuple[str, RequirementArgs | AnswerWordArgs] | None:
    """The plan requirement of the first open validity anomaly of a question variable, the only
    answer the recipe allows it; then the question to the researcher about the first word still
    open, whose answer no model can give."""
    roles = roles_of(ws)
    answered = _answered(ws)
    for anomaly in anomalies_of(ws):
        if anomaly["kind"] != "validity" or anomaly["id"] in answered:
            continue
        columns = anomaly.get("columns", [])
        if column := next((c for c in columns if roles.get(c) in ("exposure", "outcome")), None):
            return ("record_requirement", RequirementArgs(column=column, cites=anomaly["id"]))
    if waiting := open_words(ws):
        return ("answer_word", AnswerWordArgs(word=waiting[0][0]["levels"][0]))
    return None


def _refused_steps(ws: Workspace, recipe: dict[str, Any]) -> list[tuple[int, dict[str, Any], str]]:
    """The steps of the recipe the stage now refuses: their number, the step and the reason."""
    anomalies = anomalies_of(ws)
    known = {a["id"] for a in anomalies}
    by_id = {a["id"]: a for a in anomalies}
    roles = roles_of(ws)
    refused = []
    for number, raw in enumerate(recipe.get("steps", []), 1):
        if reason := recipe_refusal(RecipeStep.model_validate(raw), known, roles, by_id):
            refused.append((number, raw, reason))
    return refused


def check_cleaning_recipe(ws: Workspace) -> CheckResult:
    recipe = ws.get("cleaning_recipe")
    if recipe is None:
        return CheckResult(False, "the cleaning recipe is not written")
    steps = recipe.get("steps", [])
    anomalies = anomalies_of(ws)
    roles = roles_of(ws)
    problems = [
        f"step {number} ({raw['kind']} on {raw['column']}) is refused: {reason}; to "
        "withdraw it, send it to write_recipe_step with withdraw true"
        for number, raw, reason in _refused_steps(ws, recipe)
    ]
    if recipe.get("hash") != recipe.get("replayed_hash"):
        problems.append("the replay of the recipe does not give the same table")
    if recipe.get("steps_digest") != digest(steps):
        problems.append("the recipe changed after its replay")
    if stale := stale_steps(ws):
        problems.append(
            _named(
                "these steps cut by a rule that changed or lost its authority after they were "
                "written; send each to write_recipe_step with withdraw true to withdraw it",
                [f"{s.kind} on {s.column}" for s in stale],
            )
            or ""
        )
    answered = _answered(ws)
    open_validity = [a for a in anomalies if a["kind"] == "validity" and a["id"] not in answered]
    asked = [a["id"] for a in open_validity if _on_question_variable(a, roles)]
    problems.append(
        _named(
            "a recipe step or a plan requirement must answer these validity anomalies",
            [a["id"] for a in open_validity if a["id"] not in asked],
        )
        or ""
    )
    problems.append(
        _named(
            "the researcher must say what these words mean in their open columns (answer_word)",
            [a["id"] for a, _ in open_words(ws)],
        )
        or ""
    )
    problems.append(
        _named(
            "decide each of these doubts about values on a column of the question: a recipe "
            "step that answers it, a check that shows it, or a limit you state and leave "
            "(record_no_rule leave_as_is, citing the anomaly, with your reason)",
            [a["id"] for a in undecided_on_question(ws, answered)],
        )
        or ""
    )
    problems.append(
        _named(
            "a plan requirement must answer these anomalies of a question variable "
            "(record_requirement, citing the anomaly)",
            asked,
        )
        or ""
    )
    return _red([p for p in problems if p])


def recipe_gap(ws: Workspace) -> str:
    """What the cleaning recipe still lacks and what the researcher should answer, in plain words.
    It names columns only, never a value. Empty when nothing the researcher can answer is open."""
    recipe = ws.get("cleaning_recipe")
    if recipe is None:
        return "The cleaning steps were never written. Send the stage back so they are written."
    parts: list[str] = []
    answered = _answered(ws)
    broken = [a for a in anomalies_of(ws) if a["kind"] == "validity" and a["id"] not in answered]
    if broken:
        columns = list(dict.fromkeys(c for a in broken for c in a.get("columns", [])))
        parts.append(
            f"Some values of {short_list(columns)} break a rule of the data. Say whether those "
            "values are wrong, or whether they should stay for the analysis to handle."
        )
    no_fit = [raw["column"] for _, raw, _ in _refused_steps(ws, recipe)]
    no_fit += [s.column for s in stale_steps(ws)]
    if no_fit:
        parts.append(
            f"A cleaning step on {short_list(list(dict.fromkeys(no_fit)))} no longer fits the "
            "data. Say whether to take it out."
        )
    steps = recipe.get("steps", [])
    if recipe.get("hash") != recipe.get("replayed_hash") or recipe.get("steps_digest") != digest(
        steps
    ):
        parts.append(
            "The cleaned table does not match its cleaning steps. Send the stage back so it is "
            "built again."
        )
    return " ".join(parts)


def _on_question_variable(anomaly: dict[str, Any], roles: dict[str, str]) -> bool:
    return any(roles.get(c) in ("exposure", "outcome") for c in anomaly.get("columns", []))


def check_question_map(ws: Workspace) -> CheckResult:
    rows = question_rows(ws)
    if not rows:
        return CheckResult(False, "the question map is empty: map the question with map_question")
    known = {r["column"] for r in dictionary_of(ws)}
    problems: list[str] = []
    for r in rows:
        if r.get("kind") not in REQUIREMENT_KINDS or r.get("coverage") not in COVERAGES:
            problems.append(f"requirement {r.get('requirement')} has an unknown kind or coverage")
        elif (r["coverage"] == "gap") != (r.get("column") is None):
            problems.append(f"requirement {r.get('requirement')}: only a gap has no column")
        elif r.get("column") is not None and r["column"] not in known:
            problems.append(f"{r['column']} is not in the dictionary")
    kinds = {r.get("kind") for r in rows}
    problems += [
        f"the map has no {k} requirement" for k in ("exposure", "outcome") if k not in kinds
    ]
    outcome = ws.get("outcome")
    if outcome is None:
        problems.append("the outcome is not defined: call define_outcome")
    else:
        if outcome["column"] not in {r.get("column") for r in rows if r.get("kind") == "outcome"}:
            problems.append(f"the outcome {outcome['column']} is not an outcome column of the map")
        proposed = {q["id"] for q in (ws.get("questions") or {}).get("questions", [])}
        if is_exploring(ws) and outcome.get("question_id") not in proposed:
            problems.append("no proposed question is chosen")
    if population.pending(ws):
        problems.append(
            "the researcher has not been asked who the question is about: call ask_population"
        )
    return _red(problems)


#: The workspace object that holds the draft of the question map a model wrote before any agent
#: task: ``{"requirements": [...]}``, or ``{"requirements": None}`` when none could be written.
MAP_DRAFT = "map_draft"


def _mapped_outcome(ws: Workspace) -> str | None:
    """The column to propose as the outcome: the one the researcher approved for this same
    question on this file when the map names it among its outcome columns, else the one column
    the map names as the outcome, or None."""
    columns = {r["column"] for r in question_rows(ws) if r["kind"] == "outcome" and r["column"]}
    if (earlier := (earlier_outcome_of(ws) or {}).get("column")) in columns:
        return earlier
    return next(iter(columns)) if len(columns) == 1 else None


def question_map_draft(ws: Workspace) -> str:
    """The draft of the question map for the agent to edit: the map a model wrote from the
    researcher's question (``map_draft``) while no map is stored, then the outcome column the map
    names while none is defined. Nothing for a run that looks for its own question in the data, and
    nothing once the map and the outcome stand. The agent calls ``map_question``, ``define_outcome``
    and ``ask_population`` itself; the researcher approves the pair at ``define_outcome``."""
    if is_exploring(ws):
        return ""
    if not question_rows(ws):
        requirements = (ws.get(MAP_DRAFT) or {}).get("requirements")
        question = str((ws.get("intent") or {}).get("objective") or "").strip()
        if not requirements or not question:
            return ""
        draft = {"question": question, "requirements": requirements}
        return "map_question " + json.dumps(draft, ensure_ascii=False)
    column = _mapped_outcome(ws)
    if (
        ws.get("outcome") is None
        and column
        and outcome_refusal(ws, {"column": column, "question_id": None}) is None
    ):
        return f"define_outcome column={column}"
    return ""


def check_split(ws: Workspace) -> CheckResult:
    """The split is current, has its mask digest and keeps every unit and every set of copied rows
    in one part. A runner that counts no overlap leaves it unchecked."""
    if not question_rows(ws):
        return CheckResult(True, "waits for the question map", not_applicable=True)
    split = ws.get("split")
    stale = "the split is out of date: map_question or define_outcome decides it again"
    if split is None or split.get("inputs") != split_inputs(ws):
        return CheckResult(False, stale)
    # the stored split was sized from the arms of the weakest comparison; the same arms size it here
    stored_arms = split.get("arms")
    arms = (stored_arms[0], stored_arms[1]) if stored_arms else None
    decision = decide(ws, split["n_rows"], split["n_complete"], arms)
    if (decision.kind.value, decision.sizes) != (split["kind"], split["sizes"]):
        return CheckResult(False, stale)
    if (decision.method, decision.unit_column) != (
        split.get("method", "random_rows"),
        split.get("unit_column"),
    ):
        return CheckResult(False, stale)
    if not _SHA.fullmatch(str(split.get("mask_digest", ""))):
        return CheckResult(False, "the split has no mask digest")
    shared = split.get("overlap") or {}
    if shared.get("units") or shared.get("copies"):
        return CheckResult(
            False,
            f"{shared.get('units', 0)} units and {shared.get('copies', 0)} sets of copied rows "
            "have rows in more than one part: the split must draw each unit and each set of "
            "copies once, so it is not usable; map_question or define_outcome decides it again",
        )
    return CheckResult(True)


def _reads_no_row(ws: Workspace, entry: dict[str, Any]) -> bool:
    """A check that ran and found no row to judge (a range on a text column, say) covers nothing."""
    run = ((ws.get("data_checks") or {}).get("runs") or {}).get(entry["id"]) or {}
    return run.get("rows_checked") == 0


def _unexamined(ws: Workspace, entries: list[dict[str, Any]]) -> list[str | None]:
    """Numeric question columns without a two-sided range, unless a "no bound" entry with a reason
    says why. A question variable (exposure or outcome) can have no "no bound" entry."""
    numeric = numeric_columns(ws)
    rows = [
        r
        for r in dictionary_of(ws)
        if r["column"] in numeric and r.get("role") in ("exposure", "outcome", "covariate")
    ]
    roles = roles_of(ws)
    waived = {
        (w["kind"], frozenset(w["columns"]))
        for w in ws.get("check_waivers") or []
        if str(w.get("reason", "")).strip()
        and not (w["kind"] == "no_bound" and roles.get(w["columns"][0]) in ("exposure", "outcome"))
    }
    bounded = {
        e["columns"][0]
        for e in entries
        if e["kind"] == "range"
        and not _reads_no_row(ws, e)
        and e.get("source_mark")
        and e["params"].get("min") is not None
        and e["params"].get("max") is not None
    }
    no_bound = [
        r["column"]
        for r in rows
        if r["column"] not in bounded and ("no_bound", frozenset([r["column"]])) not in waived
    ]
    return [_named("no range check with min and max (or record_no_rule no_bound) for", no_bound)]


def check_data_checks(ws: Workspace) -> CheckResult:
    stored = ws.get("data_checks")
    if stored is None:
        return CheckResult(False, "no data checks are stored")
    entries, runs = stored["checks"], stored["runs"]
    problems = [
        _named("these checks did not run", [e["id"] for e in entries if e["id"] not in runs]),
        _named(
            "a check has no source mark", [e["id"] for e in entries if not e.get("source_mark")]
        ),
    ]
    compiled = {c.id for c in compile_dictionary(dictionary_of(ws))}
    problems.append(
        _named(
            "dictionary rules are not compiled; set the row again",
            sorted(compiled - {e["id"] for e in entries}),
        )
    )
    anomalies = {a["id"] for a in anomalies_of(ws)}
    problems.append(
        _named(
            "failing checks without an anomaly",
            [i for i, r in runs.items() if r["failing"] and f"check:{i}" not in anomalies],
        )
    )
    problems += _unexamined(ws, entries)
    problems += [
        f"check {wide['id']}, {wide['text']}; {_CORRECTED_BY.get(wide['origin'], '')}ask the "
        "researcher with confirm_rule"
        for wide in wide_failures(ws)
    ]
    problems.append(
        _named(
            "these checks read no row, so they cover nothing; set the rule on a column that "
            "holds values of its kind",
            [e["id"] for e in entries if _reads_no_row(ws, e)],
        )
    )
    # a rule the table suggested, which nobody stated, covers nothing: the agent writes a check
    stated = [e for e in entries if e.get("origin") != CODE_ORIGIN]
    covered = {c for e in stated if not _reads_no_row(ws, e) for c in e["columns"]}
    uncovered = [c for c in question_columns(ws) if c not in covered]
    problems.append(_named("no data check covers these question columns", uncovered))
    outcome = outcome_column(ws)
    if outcome and (ws.get("leakage") or {}).get("outcome") != outcome:
        problems.append("leakage flags are not computed for the outcome: call define_outcome")
    return _red([p for p in problems if p])


def data_check_draft(ws: Workspace) -> str:
    """One draft check, as JSON, for each question column that no stated check covers, built from
    the data card: the levels as the file spells them (only when the card lists every value, so the
    rule marked file holds), or the range the file holds. Nothing in it is a guess, so the agent
    keeps the spelling and changes only the bounds or the mark where its judgment differs."""
    stored = ws.get("data_checks") or {}
    entries = [e for e in stored.get("checks", []) if e.get("origin") != CODE_ORIGIN]
    covered = {c for e in entries if not _reads_no_row(ws, e) for c in e["columns"]}
    variables = {v["name"]: v for v in (ws.get("data_card") or {}).get("variables", [])}
    numeric = numeric_columns(ws)
    lines = []
    for column in question_columns(ws):
        found = variables.get(column)
        if column in covered or found is None:
            continue
        draft = _draft_check(found, column in numeric)
        if draft is not None:
            lines.append(json.dumps(draft, ensure_ascii=False))
    return "\n".join(lines)


def _outward(value: float, side: int) -> float:
    """``value`` moved one unit of its sixth significant digit toward ``side`` (-1 or 1). The card
    keeps six significant digits, so the file's own value lies within half a unit of the card's:
    the draft range never ends inside it, and a rule marked file does not fail on a boundary row."""
    exponent = math.floor(math.log10(abs(value))) if value else 0
    step = 10.0 ** (exponent - 5)
    return round(value + side * step, max(0, 5 - exponent))


def _draft_check(found: dict[str, Any], numeric: bool) -> dict[str, Any] | None:
    name, summary = found["name"], found.get("summary") or {}
    if (numeric or found.get("measure") in NUMERIC_MEASURES) and summary.get("min") is not None:
        bounds = {"min": _outward(summary["min"], -1), "max": _outward(summary["max"], 1)}
        return {"kind": "range", "columns": [name], "params": bounds, "source_mark": "file"}
    held = [x for x in found.get("values") or [] if not x.get("missing")]
    levels = listed_levels(found)
    if levels and len(levels) == len(held):
        return {
            "kind": "levels",
            "columns": [name],
            "params": {"allowed": levels},
            "source_mark": "file",
        }
    return None


def _attribute_problems(ws: Workspace) -> list[str]:
    attributes = ws.get("source_attributes") or {}
    problems = []
    if attributes.get("sampling") != "census" and not str(attributes.get("larger_set", "")).strip():
        problems.append(
            "the larger set the sample is drawn from is not named: state larger_set with "
            "set_source_attributes (empty only for a census)"
        )
    if attributes.get("represents") not in ("yes", "no", "unknown"):
        problems.append(
            "it is not stated whether the sample represents the larger set: state represents "
            "with set_source_attributes"
        )
    if attributes.get("sampling") in NON_PROBABILITY and attributes.get("represents") == "yes":
        problems.append(
            "a self-selected or convenience sample cannot be said to represent the larger set"
        )
    return problems


def check_fitness(ws: Workspace) -> CheckResult:
    computed = verdict(ws)
    if computed is None:
        missing = [
            name
            for name, value in (
                ("the question map", question_rows(ws)),
                ("the split", ws.get("split")),
                ("the source attributes (set_source_attributes)", ws.get("source_attributes")),
            )
            if not value
        ]
        return CheckResult(False, "fitness waits for " + ", ".join(missing))
    if problems := _attribute_problems(ws):
        return _red(problems)
    kind, reasons, rules = computed
    if kind is not Fitness.not_fit:  # code computed it; the researcher accepts at the end
        return CheckResult(True)
    stored = ws.get("fitness")
    if stored is None:
        return CheckResult(False, "fitness is not accepted: call accept_fitness")
    if (stored["verdict"], stored["reasons"], stored["rules"]) != (kind.value, reasons, rules):
        return CheckResult(False, "the fitness verdict is out of date: call accept_fitness again")
    if not stored.get("accepted"):
        return CheckResult(False, "fitness is not accepted")
    return CheckResult(True)


def fitness_call(ws: Workspace) -> tuple[str, AcceptArgs] | None:
    """The question to the researcher about a not_fit verdict, when only that is missing: code
    computed the verdict and its reasons, the source attributes are stated and complete, and the
    stored verdict is absent, out of date or not accepted. No other verdict needs a call. What the
    sample is stays the agent's statement."""
    if verdict(ws) is None or _attribute_problems(ws):
        return None
    return None if check_fitness(ws).ok else ("accept_fitness", AcceptArgs())


def check_disclosure(ws: Workspace) -> CheckResult:
    min_cell = limits_of(ws).min_cell
    found = disclosure_violations(build_snapshot(ws).model_dump(mode="json"), min_cell)
    found += disclosure_violations(build_data_card(ws), min_cell)
    copied = sample.leaks(ws, json.dumps(build_data_card(ws), ensure_ascii=False, default=str))
    copied += sample.leaks(ws, build_data_card_markdown(ws))
    copied += sample.leaks(ws, json.dumps(build_snapshot(ws).model_dump(mode="json")))
    if copied:
        return CheckResult(
            False, f"{copied} rows shown to a model are copied into a published file"
        )
    if found:
        return CheckResult(False, f"counts below {min_cell} appear at: {short_list(found)}")
    return CheckResult(True)


def check_harmonisation(ws: Workspace) -> CheckResult:
    state = ws.get("harmonisation")
    if state is None:
        return CheckResult(True, "no validation source", not_applicable=True)
    answered = {p["primary_column"] for p in state["pairs"]} | {
        a["column"] for a in state["absent"]
    }
    floor = limits_of(ws).harmonise_min_overlap
    problems = [
        _named(
            "no pair or recorded absence in the validation source for",
            [c for c in question_columns(ws) if c not in answered],
        ),
        _named(
            f"the overlap of levels is below {floor} for",
            [p["primary_column"] for p in state["pairs"] if p["overlap"] < floor],
        ),
        None if state.get("normalisation") else "the text normalisation is not recorded",
    ]
    return _red([p for p in problems if p])


def check_gap_search(ws: Workspace) -> CheckResult:
    """Every gap requirement of the question map has a public data search on record."""
    limits = limits_of(ws)
    if not limits.discover:
        return CheckResult(True, "public data search is off", not_applicable=True)
    gaps = gap_labels(ws)
    if not gaps:
        return CheckResult(True, "the question map has no gap", not_applicable=True)
    done = searches(ws, "coverage_gap")
    searched = searched_gaps(ws)  # a failed search covers nothing; the card names it
    if missing := [g for g in gaps if g not in searched]:
        if len(done) >= limits.discover_passes:
            return CheckResult(True)  # every search the settings allow was spent
        return CheckResult(
            False,
            _named("no public data search (search_public_data, reason coverage_gap) for", missing)
            or "",
        )
    return CheckResult(True)


def waits_for_a_source(check: Callable[[Workspace], CheckResult]) -> Callable[..., CheckResult]:
    """``check``, red with a plain reason while the run has no source yet."""

    def checked(ws: Workspace) -> CheckResult:
        if not sources_of(ws):
            return CheckResult(False, "waits for a source: the run has no dataset yet")
        return check(ws)

    return checked
