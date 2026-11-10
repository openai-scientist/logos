"""The contract items of the engine: one check per item, each over the workspace only.

A check never reads a table or a setting. It compares what the tools stored with what the rest of
the workspace implies, so a value that went stale after another change reads as red. An item that
does not apply to the run passes on its own."""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

from logos_engine.harness import Actor, CheckResult, Workspace
from logos_tables.checks import compile_dictionary
from logos_tables.masks import TOKEN_ANOMALY
from logos_tables.quality import disclosure_violations
from logos_tables.recipe import RecipeStep

from logos_dataset import describe
from logos_dataset.data.recipe import recipe_refusal
from logos_dataset.derived import decide, digest, split_inputs, verdict
from logos_dataset.handoff import build_data_card, build_snapshot
from logos_dataset.tools.cleaning import RequirementArgs
from logos_dataset.tools.dictionary import DescribeArgs, undescribed
from logos_dataset.tools.fitness import AcceptArgs
from logos_dataset.tools.public import gap_labels, searches
from logos_dataset.workspace import (
    COVERAGES,
    MARKS,
    PRIMARY,
    REQUIREMENT_KINDS,
    ROLES,
    TIME_AXES,
    anomalies_of,
    dictionary_of,
    findings_of,
    is_exploring,
    limits_of,
    outcome_column,
    put,
    question_columns,
    question_rows,
    roles_of,
    short_list,
    source_ids,
    sources_of,
)

_SHA = re.compile(r"[a-f0-9]{64}")
#: The anomaly kinds that need a recipe step or a plan requirement. A near_copy, a scale_shift or a
#: unit_break is stated in the fitness reasons instead; a suspect_code or extreme_values anomaly
#: becomes a sensitivity request; a plausibility anomaly stays a finding.
ANSWERED_KINDS = ("validity", TOKEN_ANOMALY)
_DIMENSIONS = ("completeness", "validity", "consistency", "uniqueness")
_RULE_FIELDS = ("min", "max", "levels", "unique")
_SHOWN_PROBLEMS = 3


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
                if r.get("type") == "numeric"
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


def requirement_call(ws: Workspace) -> tuple[str, RequirementArgs] | None:
    """The plan requirement of the first open validity anomaly of a question variable: the only
    answer the recipe allows it. A token_as_missing anomaly needs judgment and stays the agent's."""
    roles = roles_of(ws)
    steps = (ws.get("cleaning_recipe") or {}).get("steps", [])
    answered = {s["cites"] for s in steps} | {
        p["anomaly_id"] for p in ws.get("plan_requirements") or []
    }
    for anomaly in anomalies_of(ws):
        if anomaly["kind"] != "validity" or anomaly["id"] in answered:
            continue
        columns = anomaly.get("columns", [])
        if column := next((c for c in columns if roles.get(c) in ("exposure", "outcome")), None):
            return ("record_requirement", RequirementArgs(column=column, cites=anomaly["id"]))
    return None


def check_cleaning_recipe(ws: Workspace) -> CheckResult:
    recipe = ws.get("cleaning_recipe")
    if recipe is None:
        return CheckResult(False, "the cleaning recipe is not written")
    steps = recipe.get("steps", [])
    anomalies = anomalies_of(ws)
    known = {a["id"] for a in anomalies}
    by_id = {a["id"]: a for a in anomalies}
    roles = roles_of(ws)
    problems: list[str] = []
    for number, raw in enumerate(steps, 1):
        reason = recipe_refusal(RecipeStep.model_validate(raw), known, roles, by_id)
        if reason:
            problems.append(
                f"step {number} ({raw['kind']} on {raw['column']}) is refused: {reason}; to "
                "withdraw it, send the same step again with write_recipe_step"
            )
    if recipe.get("hash") != recipe.get("replayed_hash"):
        problems.append("the replay of the recipe does not give the same table")
    if recipe.get("steps_digest") != digest(steps):
        problems.append("the recipe changed after its replay")
    answered = {s["cites"] for s in steps} | {
        p["anomaly_id"] for p in ws.get("plan_requirements") or []
    }
    open_validity = [
        a for a in anomalies if a["kind"] in ANSWERED_KINDS and a["id"] not in answered
    ]
    asked = [a["id"] for a in open_validity if _on_question_variable(a, roles)]
    problems.append(
        _named(
            "a recipe step or a plan requirement must answer these validity and token_as_missing "
            "anomalies",
            [a["id"] for a in open_validity if a["id"] not in asked],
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
    return _red(problems)


def check_split(ws: Workspace) -> CheckResult:
    """The split is current, has its mask digest and keeps every unit and every set of copied rows
    in one part. A runner that counts no overlap leaves it unchecked."""
    if not question_rows(ws):
        return CheckResult(True, "waits for the question map", not_applicable=True)
    split = ws.get("split")
    stale = "the split is out of date: map_question or define_outcome decides it again"
    if split is None or split.get("inputs") != split_inputs(ws):
        return CheckResult(False, stale)
    decision = decide(ws, split["n_rows"], split["n_complete"])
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
    rows = [
        r
        for r in dictionary_of(ws)
        if r.get("type") == "numeric" and r.get("role") in ("exposure", "outcome", "covariate")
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
    problems.append(
        _named(
            "these checks read no row, so they cover nothing; set the rule on a column that "
            "holds values of its kind",
            [e["id"] for e in entries if _reads_no_row(ws, e)],
        )
    )
    covered = {c for e in entries if not _reads_no_row(ws, e) for c in e["columns"]}
    uncovered = [c for c in question_columns(ws) if c not in covered]
    problems.append(_named("no data check covers these question columns", uncovered))
    outcome = outcome_column(ws)
    if outcome and (ws.get("leakage") or {}).get("outcome") != outcome:
        problems.append("leakage flags are not computed for the outcome: call define_outcome")
    return _red([p for p in problems if p])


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
    if attributes.get("sampling") == "self_selected" and attributes.get("represents") == "yes":
        problems.append("a self-selected sample cannot be said to represent the larger set")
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
    stored = ws.get("fitness")
    if stored is None:
        return CheckResult(False, "fitness is not accepted: call accept_fitness")
    kind, reasons, rules = computed
    if (stored["verdict"], stored["reasons"], stored["rules"]) != (kind.value, reasons, rules):
        return CheckResult(False, "the fitness verdict is out of date: call accept_fitness again")
    if not stored.get("accepted"):
        return CheckResult(False, "fitness is not accepted")
    return CheckResult(True)


def fitness_call(ws: Workspace) -> tuple[str, AcceptArgs] | None:
    """The acceptance of the verdict, when only that is missing: code computed the verdict and its
    reasons, the source attributes are stated and complete, and the stored verdict is absent, out
    of date or not accepted. The call keeps its permission level: a not_fit verdict still goes to
    the researcher. What the sample is stays the agent's statement."""
    if verdict(ws) is None or _attribute_problems(ws):
        return None
    return None if check_fitness(ws).ok else ("accept_fitness", AcceptArgs())


def check_disclosure(ws: Workspace) -> CheckResult:
    min_cell = limits_of(ws).min_cell
    found = disclosure_violations(build_snapshot(ws).model_dump(mode="json"), min_cell)
    found += disclosure_violations(build_data_card(ws), min_cell)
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
    searched = {g for s in done for g in s["gaps"]}
    if missing := [g for g in gaps if g not in searched]:
        if len(done) >= limits.discover_passes:
            return CheckResult(True)  # every search the settings allow was spent
        return CheckResult(
            False,
            _named("no public data search (search_public_data, reason coverage_gap) for", missing)
            or "",
        )
    return CheckResult(True)


#: The checks that state a fact about a column and claim no defect: such a finding has no cause to
#: look into.
NOTE_CHECKS = frozenset({"measure_assumed", "outside_scope", "possible_pii"})


def unexplained(ws: Workspace) -> list[str]:
    """The ids of the findings that claim a defect and have no disposition yet."""
    done = {d["finding_id"] for d in ws.get("dispositions") or []}
    return [
        f["id"] for f in findings_of(ws) if f["check_id"] not in NOTE_CHECKS and f["id"] not in done
    ]


def check_dispositions(ws: Workspace) -> CheckResult:
    """Every finding that claims a defect has a disposition. ``unknown`` is one: the item asks the
    agent to look, never to find a cause."""
    missing = unexplained(ws)
    if not missing:
        return CheckResult(True)
    return CheckResult(
        False,
        _named(
            "no disposition (investigate, then record_disposition; unknown is allowed) for",
            missing,
        )
        or "",
    )


def leave_unknown(ws: Workspace) -> bool:
    """What code does when the repair has ended: a finding the agent did not explain gets the
    disposition ``unknown``, with no evidence, so the item never goes to the researcher."""
    missing = unexplained(ws)
    if not missing:
        return False
    given = list(ws.get("dispositions") or [])
    put(
        ws,
        "dispositions",
        [*given, *({"finding_id": i, "label": "unknown", "evidence": []} for i in missing)],
        Actor.code,
    )
    return True


def waits_for_a_source(check: Callable[[Workspace], CheckResult]) -> Callable[..., CheckResult]:
    """``check``, red with a plain reason while the run has no source yet."""

    def checked(ws: Workspace) -> CheckResult:
        if not sources_of(ws):
            return CheckResult(False, "waits for a source: the run has no dataset yet")
        return check(ws)

    return checked
