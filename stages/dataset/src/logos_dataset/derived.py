"""Values computed from the tables and stored in the workspace: data checks and their anomalies,
the split and the fitness verdict. Every computation over a table goes through ``tables.ask``,
so it runs where the table is. Tools call these after a change, and the
contract checks compare the stored values with what the workspace now implies."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Collection
from dataclasses import replace
from typing import Any

from logos_contract import TableRecipe
from logos_contract.artifacts.dataset import NUMERIC_MEASURES
from logos_contract.handoff import Fitness
from logos_contract.handoff_dataset import (
    TIME_TIERS,
    Claim,
    Finding,
    PairFitness,
    SensitivityRequest,
    Timeline,
)
from logos_contract.handoff_decisions import COLUMN_TIME, Decision
from logos_engine import RunContext
from logos_engine.harness import Actor, Workspace
from logos_engine.harness.derive import current_derivations
from logos_tables.checks import CROSS_KINDS, DataCheck, compile_dictionary, level_text
from logos_tables.power import normal_two_group_mde
from logos_tables.quality import names_small, suppress_counts
from logos_tables.recipe import KEEP_WORD, RecipeStep, kept_words
from logos_tables.split import COPY_RULE, PART_NAMES, coarsest_unit

from logos_dataset import ledger, outcome_floor, screen, table_profile, tables
from logos_dataset.card import after_recipe, columns_recounted, listed_levels
from logos_dataset.data.fitness import fitness
from logos_dataset.data.pair_fitness import (
    PairFacts,
    covariates_of,
    exploratory_pair_fitness,
    incomplete_reason,
    pair_fitness,
    pairs_of,
    weakest_arm_name,
    weakest_arms,
)
from logos_dataset.data.recipe import (
    CUT_BY,
    PLAUSIBILITY,
    REGISTRY,
    SUSPICION_KINDS,
    UNCONFIRMED_RULE,
    UNPLACED_PREFIX,
)
from logos_dataset.data.split import SplitDecision, decide_split
from logos_dataset.finding_text import with_code_answer, with_zero_answer
from logos_dataset.workspace import (
    CODE_KEEP,
    CODE_KIND,
    CODE_MISSING,
    CROSS_PREFIX,
    NAMED_SUSPECT_CODES,
    PRIMARY,
    anomalies_of,
    code_answers,
    complete_columns,
    current_leads,
    declared_outcomes,
    dictionary_of,
    explored_columns,
    findings_of,
    is_exploring,
    limits_of,
    outcome_column,
    published_split,
    put,
    put_anomalies,
    put_findings,
    question_columns,
    question_outcomes,
    question_rows,
    scope_columns,
    sources_of,
    with_exploration_statistics,
)

#: The anomaly kind of each kind of data check.
ANOMALY_KIND = {
    "range": "validity",
    "levels": "validity",
    "not_greater": "consistency",
    "unique": "duplicate_keys",
    "not_missing": "missing",
    **dict.fromkeys(CROSS_KINDS, "consistency"),
}
#: Where a check of the table's own suggestion lives in ``data_checks``; its rule stays a candidate
#: (source mark ``data``) until the researcher confirms it.
CODE_ORIGIN = "code"
DATA_MARK = "data"
#: The sources whose rule may change a value. A rule only a model states is a reading; a rule marked
#: file describes the values the file holds, so a value that fails it contradicts the mark; a rule
#: marked codebook is a model's reading of a document, a proposal until the researcher confirms it.
#: A range marked registry holds the limits code keeps for a kind that fits the column (``kinds``).
CUT_SOURCES = ("researcher", REGISTRY)
PART_LABELS = {name: code for code, name in PART_NAMES.items()}
_RULE_KEYS = ("id", "kind", "columns", "params", "source_mark")
_QUALITY_KINDS = {
    "validity": ("range", "levels"),
    "consistency": ("not_greater", "unique", *CROSS_KINDS),
}


def digest(value: Any) -> str:
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode()).hexdigest()


# -- data checks ---------------------------------------------------------------------------------


def all_checks(ws: Workspace) -> list[DataCheck]:
    """Every check a recipe step may cite: the checks that stand now. A step that cut by a check
    that was replaced or changed has left the recipe (``withdraw_stale_steps``)."""
    return [DataCheck.model_validate(c) for c in (ws.get("data_checks") or {}).get("checks", [])]


def proposed_checks(ws: Workspace) -> list[dict[str, Any]]:
    return [c for c in (ws.get("data_checks") or {}).get("checks", []) if c["origin"] == "proposed"]


def check_entry(check: DataCheck, origin: str) -> dict[str, Any]:
    """A check as the workspace stores it, with where it came from."""
    return {**check.model_dump(mode="json"), "origin": origin}


def kept_words_only(steps: list[dict[str, Any]]) -> TableRecipe:
    """The steps that keep a word as an answer: a table read with them is the table as read, with
    those words as values. A step that cuts a value cites a check run on this table."""
    return TableRecipe(steps=[s for s in steps if s["kind"] == KEEP_WORD])


def _runnable(entry: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in entry.items() if k not in ("origin", "evidence")}


def reads_outcome(ws: Workspace, entry: dict[str, Any]) -> bool:
    """Whether the check ``entry`` reads an outcome of the question with another column."""
    return tables.reads_outcome(ws, tables.call("checks", checks=[{"columns": entry["columns"]}]))


def _runs_of(ctx: RunContext, ws: Workspace, checks: list[dict[str, Any]]) -> dict[str, Any]:
    """Open-case checks use the cleaned table on which the exploration mask was drawn."""
    open_case = is_exploring(ws)
    stored_recipe = ws.get("cleaning_recipe") or {}
    recipe = recipe_of(ws) if open_case else kept_words_only(stored_recipe.get("steps", []))
    joint = [c for c in checks if open_case or reads_outcome(ws, c)]
    runs: dict[str, Any] = {}
    if rest := [c for c in checks if c not in joint]:
        runs.update(tables.ask_one(ctx, ws, PRIMARY, "checks", recipe, checks=rest).get("runs", {}))
    if joint and (rows := screen.exploration_rows(ws)) is not None:
        mask = (ws.get("split") or {}).get("mask_digest") if open_case else None
        call = tables.call("checks", checks=joint, rows=rows)
        (answer,) = tables.ask(ctx, ws, PRIMARY, [call], recipe, mask)
        basis = {"recipe_hash": stored_recipe.get("hash"), "mask_digest": mask} if open_case else {}
        runs.update(
            {
                key: {**run, "rows": "exploration", **basis}
                for key, run in answer.get("runs", {}).items()
            }
        )
    return runs


def _per_answer(ws: Workspace, entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """``entries`` with the delimiter of the data card on each levels check of a column of several
    answers per row, so the check reads each answer as the card lists it, not the whole cell."""
    delimiters = {
        v["name"]: v["delimiter"]
        for v in (ws.get("data_card") or {}).get("variables", [])
        if v.get("kind") == "multi_response" and v.get("delimiter")
    }
    return [
        {**e, "params": {**e["params"], "delimiter": delimiters[e["columns"][0]]}}
        if e["kind"] == "levels" and e["columns"][0] in delimiters
        else e
        for e in entries
    ]


def trial_runs(ctx: RunContext, ws: Workspace, entries: list[dict[str, Any]]) -> dict[str, Any]:
    """The runs of ``entries`` on the table checks run on, by id; nothing is stored or changed."""
    return _runs_of(ctx, ws, [_runnable(e) for e in _per_answer(ws, entries)])


def run_checks(
    ctx: RunContext,
    ws: Workspace,
    proposed: list[dict[str, Any]] | None = None,
    columns_changed: Collection[str] = (),
) -> None:
    """Compile the dictionary, add the proposed checks and run every one that is new, changed or
    on one of ``columns_changed`` on the primary table with the words the recipe keeps. A failing
    check is an anomaly; the quality profile follows the runs."""
    keep = proposed_checks(ws) if proposed is None else proposed
    compiled = [check_entry(c, "dictionary") for c in compile_dictionary(dictionary_of(ws))]
    taken = {c["id"] for c in compiled}
    entries = compiled + [c for c in keep if c["id"] not in taken]
    entries += [c for c in cross_entries(ws) if c["id"] not in {e["id"] for e in entries}]
    from logos_dataset import kinds as column_kinds  # it reads this module

    entries += [c for c in column_kinds.entries(ws) if c["id"] not in {e["id"] for e in entries}]
    entries = _per_answer(ws, entries)
    before = ws.get("data_checks") or {}
    old = {c["id"]: c for c in before.get("checks", [])}
    mask = (ws.get("split") or {}).get("mask_digest")
    recipe_hash = (ws.get("cleaning_recipe") or {}).get("hash")
    runs: dict[str, Any] = {}
    fresh = []
    for entry in entries:
        prior = (before.get("runs") or {}).get(entry["id"])
        changed = set(entry["columns"]) & set(columns_changed)
        # a run of a check that reads an outcome with another column stands for the rows of the
        # split of the day, so it is counted again
        if (
            prior is not None
            and old.get(entry["id"]) == entry
            and not changed
            and (
                prior.get("rows") == "exploration"
                and prior.get("mask_digest") == mask
                and prior.get("recipe_hash") == recipe_hash
                if is_exploring(ws)
                else not reads_outcome(ws, entry)
            )
        ):
            runs[entry["id"]] = prior
        else:
            fresh.append(_runnable(entry))
    if fresh:
        runs.update(_runs_of(ctx, ws, fresh))
    put(ws, "data_checks", {"checks": entries, "runs": runs}, Actor.code)
    min_cell = limits_of(ws).min_cell
    found = [
        _anomaly(e, runs[e["id"]], min_cell)
        for e in entries
        if runs.get(e["id"], {}).get("failing")
    ]
    put_anomalies(ws, found, drop_prefix="check:")
    put_findings(
        ws, [_rule_finding(a, runs) for a in found if a["kind"] in (PLAUSIBILITY, UNCONFIRMED_RULE)]
    )
    quality = (ws.get("profile") or {}).get(PRIMARY)
    if quality is not None:
        profile = dict(ws.get("profile") or {})
        profile[PRIMARY] = fill_quality(quality, entries, runs)
        put(ws, "profile", profile, Actor.code)
    _prune_requirements(ws)
    withdraw_stale_steps(ctx, ws)
    if screen.declared_bounds(before) != screen.declared_bounds(ws.get("data_checks")):
        screen.refresh(ctx, ws)  # the published scale changed what floor_ceiling reads


def _prune_requirements(ws: Workspace) -> None:
    """Drop each plan requirement whose anomaly is gone or no longer a rule with an authority
    behind it: the rule it stood on was replaced, changed or lost the researcher."""
    held = {a["id"] for a in anomalies_of(ws) if a["kind"] in CUT_BY}
    stored = list(ws.get("plan_requirements") or [])
    kept = [
        p
        for p in stored
        if p.get("anomaly_id") in held or str(p.get("anomaly_id")).startswith(UNPLACED_PREFIX)
    ]
    if len(kept) < len(stored):
        put(ws, "plan_requirements", kept, Actor.code)


def _rule_finding(anomaly: dict[str, Any], runs: dict[str, Any]) -> Finding:
    """The plausibility finding of a failing check whose rule has no source that may cut."""
    check_id = anomaly["id"].removeprefix("check:")
    run = runs[check_id]
    return Finding(
        id=anomaly["id"],
        check_id=check_id,
        category="plausibility",
        columns=anomaly["columns"],
        counts={k: run[k] for k in ("failing", "rows_checked") if run.get(k) is not None},
        text=anomaly["text"],
    )


def _holds_rows(anomaly: dict[str, Any]) -> bool:
    """Whether a statistical doubt about values names rows a later stage can leave out. A column
    that is only lopsided has none (``n_rows`` 0): it stays a finding and asks for no fork. A count
    hidden under the minimum cell (None) still has rows."""
    return (anomaly.get("counts") or {}).get("n_rows", 1) != 0


def sensitivity_requests(ws: Workspace) -> list[SensitivityRequest]:
    """What the later stages must analyse both ways, for the columns of the question map. No test on
    a table can rule out that cells are missing because of their own value, so a column with an
    empty cell has a request, unless it is only a population filter or every empty cell lies at
    levels where no row has a value; a statistical doubt about values has one per anomaly that
    names rows to leave out and that no recipe step answered. A cell is empty in the table after
    the recipe: a value the recipe cut counts, and a word the recipe keeps as an answer does not."""
    asked = explored_columns(ws)
    answered = {step.cites for step in recipe_steps(ws)}
    counted = ws.get("pair_complete") or {}
    filled = counted.get("columns") or {}
    variables = {v["name"]: v for v in cleaned_card(ws).get("variables", [])}

    def has_empty(column: str) -> bool:
        if column in filled and counted.get("rows") is not None:
            return filled[column] < counted["rows"]
        # a share rounds one empty cell of many rows away; a column not counted is not complete
        return ((variables.get(column) or {}).get("summary") or {}).get("n_missing", 1) != 0

    kinds = {
        f["columns"][0]: f["counts"]
        for f in findings_of(ws)
        if f["check_id"] == "blank_kinds" and f["columns"]
    }
    rows = question_rows(ws)
    population_only = {r["column"] for r in rows if r["kind"] == "population"} - {
        r["column"] for r in rows if r["kind"] != "population"
    }

    def only_closed(column: str) -> bool:
        """Whether every empty cell lies at levels where no row has a value: an imputation there
        would give a value to people the table holds no answer of at all."""
        counts = kinds.get(column) or {}
        closed = counts.get("n_not_asked")
        return bool(closed) and closed == counts.get("n_missing")

    def closed_note(column: str) -> str:
        closed = (kinds.get(column) or {}).get("n_not_asked")
        if not closed:
            return ""
        return (
            f"; {closed} of its empty cells sit at levels where no row has a value and this "
            "analysis does not cover them"
        )

    requests = [
        SensitivityRequest(
            id=f"mnar:{column}",
            column=column,
            kind="missing_not_at_random",
            reason=f"{column} has empty cells and the table cannot show whether they are empty "
            f"because of the value they would hold{closed_note(column)}",
        )
        for column in asked
        if has_empty(column) and column not in population_only and not only_closed(column)
    ]
    distance = limits_of(ws).outlier_distance
    said = code_answers(ws)
    requests += [
        SensitivityRequest(
            id=f"suspicion:{anomaly['id']}",
            column=column,
            kind=anomaly["kind"],
            reason=(
                f"{column} holds the code {anomaly['value']}, which the researcher reads as a "
                "missing value; the values stay in the table and a later stage analyses the "
                "column both ways"
                if said.get(anomaly["id"]) == CODE_MISSING
                else f"{column} holds values that look wrong to a statistical check; they stay in "
                "the table because no rule the researcher confirmed rules them out"
            ),
            anomaly_id=anomaly["id"],
            value=str(anomaly["value"]) if anomaly["kind"] == "suspect_code" else None,
            distance=distance if anomaly["kind"] == "extreme_values" else None,
        )
        for anomaly in anomalies_of(ws)
        if anomaly["kind"] in SUSPICION_KINDS
        and _holds_rows(anomaly)
        and anomaly["id"] not in answered
        and said.get(anomaly["id"]) != CODE_KEEP
        for column in anomaly["columns"]
        if column in asked
    ]
    rules = {c["id"]: c for c in (ws.get("data_checks") or {}).get("checks", [])}
    requests += [
        SensitivityRequest(
            id=f"rule:{anomaly['id']}",
            column=column,
            kind=UNCONFIRMED_RULE,
            reason=f"a codebook rules out some values of {column} but the researcher has not "
            "confirmed the rule, so they stay in the table",
            anomaly_id=anomaly["id"],
            rule={k: rules[anomaly["id"].removeprefix("check:")][k] for k in ("kind", "params")},
        )
        for anomaly in anomalies_of(ws)
        if anomaly["kind"] == UNCONFIRMED_RULE
        for column in anomaly["columns"]
        if column in asked
    ]
    # a value the agent named that no screening flagged and that nobody read (the researcher did
    # not know, or was not asked to the end): it stays, and a later stage analyses it both ways
    covered = {(r.column, r.value) for r in requests if r.value is not None}
    read = {
        (a["column"], str(value))
        for a in (ws.get("confirmations") or {}).get("answers") or []
        if a["kind"] == CODE_KIND
        for value, status in (a["answer"].get("values") or {}).items()
        if status in (CODE_MISSING, CODE_KEEP)
    }
    named = [
        key.removeprefix(f"{CODE_KIND}:").rpartition(":")
        for key in dict.fromkeys(
            [
                *((ws.get("confirmations") or {}).get("asked") or []),
                *(ws.get(NAMED_SUSPECT_CODES) or []),
            ]
        )
        if key.startswith(f"{CODE_KIND}:")
    ]
    named_scope = set(scope_columns(ws))
    requests += [
        SensitivityRequest(
            id=f"named:{column}:{value}",
            column=column,
            kind="suspect_code",
            reason=f"{column} holds the value {value}, which may stand for a measure nobody took; "
            "nobody confirmed a reading, so the values stay in the table and a later stage "
            "analyses the column both ways",
            value=value,
        )
        for column, _, value in named
        if column in named_scope and (column, value) not in covered and (column, value) not in read
    ]
    requests += [
        SensitivityRequest(
            id=f"floor:{item['column']}",
            column=item["column"],
            kind="suspect_code",
            reason=outcome_floor.reason_of(item),
            value=outcome_floor.ZERO,
        )
        for item in outcome_floor.doubted(ws)
    ]
    from logos_dataset import kinds as column_kinds  # it reads this module

    return requests + column_kinds.sensitivity(ws)


def cross_entries(ws: Workspace) -> list[dict[str, Any]]:
    """The data checks of the rules the table suggests. A rule is a candidate (source mark ``data``)
    until the researcher confirms it with ``confirm_rule``; a model never makes one effective."""
    return [
        {
            "id": rule["id"],
            "kind": rule["family"],
            "columns": rule["columns"],
            "params": rule["params"],
            "source_mark": "researcher" if rule.get("confirmed") else DATA_MARK,
            "origin": CODE_ORIGIN,
        }
        for rule in (ws.get("cross_rules") or {}).get("rules", [])
    ]


def _rule_id(rule: dict[str, Any]) -> str:
    base = f"{CROSS_PREFIX}{rule['family']}:{'+'.join(rule['columns'])}"
    if rule["family"] == "conditional_levels":  # one rule per level of the gate column
        return f"{base}:{rule['params']['when'][0]}"
    return base


def refresh_cross_rules(ctx: RunContext, ws: Workspace) -> None:
    """Find the rules between columns that the table suggests for the columns of the question, and
    run them as data checks. The outcome is read only through its empty cells, and once the table
    has a split every value is read on its exploration rows (``tables.answered``). Nothing changes
    when the question, the columns and their kinds are as the last search left them. A column that
    only says who the question is about is a filter and anchors no rule, so the answer to who the
    question is about searches nothing again."""
    anchors = complete_columns(ws)
    if not anchors:
        return
    limits, rows = limits_of(ws), dictionary_of(ws)
    variables = {v["name"]: v for v in cleaned_card(ws).get("variables", [])}
    units: dict[str, list[str]] = {}
    for row in rows:
        unit = str(row.get("unit") or "").strip().lower()
        if unit and row.get("type") == "numeric" and row.get("role") != "key":
            units.setdefault(unit, []).append(row["column"])
    numeric = [r["column"] for r in rows if r.get("type") == "numeric" and r.get("role") != "key"]
    args = {
        "anchors": anchors,
        "mask_only": declared_outcomes(ws),
        "dates": [r["column"] for r in rows if r.get("type") == "date"],
        "numeric": numeric,
        "categorical": [
            name
            for name, v in variables.items()
            if v.get("type") == "string"
            and v.get("kind") == "single"
            and "many_levels" not in (v.get("flags") or [])
        ],
        "years": [
            r["column"]
            for r in rows
            if r["column"] in numeric and "year" in str(r.get("unit") or "").lower()
        ],
        "unit_groups": {u: c for u, c in units.items() if len(c) > 1},
        "min_cell": limits.min_cell,
        "min_rows": limits.cross_rule_min_rows,
        "violation_max": limits.cross_rule_violation_max,
        "gate_violation_max": limits.cross_gate_violation_max,
        "conditional_violation_max": limits.cross_conditional_violation_max,
        "conditional_outside_max": limits.cross_conditional_outside_max,
        "sum_tolerance": limits.cross_sum_tolerance,
        "start_age": limits.cross_start_age,
        "order_min_rank_r": limits.cross_order_min_rank_r,
        "max_per_family": limits.cross_rules_per_family,
        "ordinal_max_levels": limits.ordinal_max_levels,
    }
    steps = (ws.get("cleaning_recipe") or {}).get("steps", [])
    # once the table has a split the rules are read on its exploration rows, so a new split reads
    # them again
    split = tables.run_split(ws)
    kept = [s for s in steps if s["kind"] == KEEP_WORD]
    inputs = digest([args, kept, *([split] if split else [])])
    stored = ws.get("cross_rules") or {}
    if stored.get("inputs") == inputs:
        return
    # these rules are suggestions: an answer the firewall withheld must not stop the question
    (answer,) = tables.answered(
        ctx, ws, PRIMARY, [tables.call("cross_rules", **args)], kept_words_only(steps)
    )
    if "candidates" not in answer:  # the table could not answer: the last rules stand
        return
    earlier = {r["id"]: r for r in stored.get("rules", [])}
    rules = []
    for found in answer["candidates"]:
        rule_id = _rule_id(found)
        rules.append(
            {**found, "id": rule_id, "confirmed": bool(earlier.get(rule_id, {}).get("confirmed"))}
        )
    put(ws, "cross_rules", {"inputs": inputs, "rules": rules}, Actor.code)
    run_checks(ctx, ws)


def _held(failing: int, checked: int, min_cell: int) -> str:
    """``failing`` of ``checked`` rows as text; a count between 1 and ``min_cell - 1`` shows as
    "some", as the snapshot shows it, and a count that leaves so few rows shows as "almost all"."""
    shown = suppress_counts({"failing": failing, "checked": checked}, min_cell)
    counts = ["some" if shown[k] is None else str(shown[k]) for k in ("failing", "checked")]
    if shown["failing"] is not None and names_small(failing, checked, min_cell):
        counts[0] = "almost all"
    return f"{counts[0]} of the {counts[1]} rows checked"


def wide_count(ws: Workspace, run: dict[str, Any]) -> str | None:
    """The failing rows of ``run`` as text when they are more than ``check_fail_share_max`` of
    the rows it read, with their share when the counts show; None when they are not."""
    limits = limits_of(ws)
    failing, checked = run.get("failing") or 0, run.get("rows_checked") or 0
    if not checked or failing / checked <= limits.check_fail_share_max:
        return None
    held = _held(failing, checked, limits.min_cell)
    return f"{held} ({failing / checked:.1%})" if held.split()[0].isdigit() else held


#: The marks of a rule that no passage or answer backs: it is the assistant's reading or what the
#: file shows.
_UNBACKED = ("model", "file")


def bounds_from_data(ws: Workspace, check: dict[str, Any]) -> list[str]:
    """The bounds (``min``, ``max``) of a range check that an unbacked rule took from the data: a
    bound equal to the lowest or highest value the data card shows for its column. Such a bound
    rules out no row, so the check passes by construction and is no test of the column."""
    if check.get("kind") != "range" or check.get("source_mark") not in _UNBACKED:
        return []
    column = check["columns"][0]
    found = next(
        (v for v in (ws.get("data_card") or {}).get("variables") or [] if v["name"] == column), {}
    )
    params = check.get("params") or {}
    if not found:
        return []
    seen = [with_exploration_statistics(ws, found)["summary"]]
    if not is_exploring(ws):
        seen.append(found.get("summary") or {})
    return [
        bound
        for bound in ("min", "max")
        if params.get(bound) is not None
        and any(
            s.get(bound) is not None and float(f"{float(params[bound]):.6g}") == s[bound]
            for s in seen
        )
    ]


def wide_failures(ws: Workspace) -> list[dict[str, Any]]:
    """The checks that fail on more than ``check_fail_share_max`` of the rows they read and whose
    rule no researcher confirmed, each with its columns and a sentence of counts from code. A wrong
    rule and a real problem of the column look the same here, so neither passes as settled."""
    stored = ws.get("data_checks") or {}
    found = []
    for check in stored.get("checks", []):
        run = (stored.get("runs") or {}).get(check["id"]) or {}
        held = wide_count(ws, run)
        if held is None or check.get("source_mark") in CUT_SOURCES:
            continue
        columns = " and ".join(check["columns"])
        text = (
            f"{columns}: {held} fail a rule set for this column: the rule may be wrong or the "
            "values may be, so check both"
        )
        found.append(
            {
                "id": check["id"],
                "origin": check.get("origin"),
                "columns": list(check["columns"]),
                "text": text,
            }
        )
    return found


def _number(value: Any) -> str:
    return str(int(value)) if float(value).is_integer() else str(value)


def _said(names: Any) -> str:
    return ", ".join(str(n) for n in names)


def rule_sentence(check: dict[str, Any]) -> str:
    """A rule between columns in plain words, from its columns and parameters."""
    cols, params, kind = check["columns"], check.get("params") or {}, check["kind"]
    if kind == "not_greater":
        return f"{cols[0]} must not exceed {cols[1]}"
    if kind == "date_order":
        return f"{cols[0]} must not be later than {cols[1]}"
    if kind == "sum_equals":
        return f"{cols[0]} must equal {' + '.join(cols[1:])}"
    if kind == "not_asked":
        return f"{cols[1]} must be empty when {cols[0]} is {_said(params.get('levels', []))}"
    if kind == "conditional_levels":
        return (
            f"{cols[1]} must be {_said(params.get('allowed', []))} when {cols[0]} is "
            f"{_said(params.get('when', []))}"
        )
    start = params.get("start_age")
    return (
        f"{cols[0]} must not exceed what the age band in {cols[1]} allows, counting from age "
        f"{start}"
    )


def _check_text(check: dict[str, Any], run: dict[str, Any], min_cell: int) -> str:
    """What the failing check means, from its own rule and counts."""
    cols, params, kind = check["columns"], check.get("params") or {}, check["kind"]
    held = _held(run["failing"], run["rows_checked"], min_cell)
    if kind in CROSS_KINDS or (kind == "not_greater" and check.get("source_mark") == DATA_MARK):
        basis = {
            DATA_MARK: "the table itself suggests this rule (almost every row obeys it), nobody "
            "stated it: the values stay and this is a finding until the researcher confirms "
            "the rule",
            "researcher": "the researcher confirmed this rule, so a cleaning recipe step or a "
            "plan requirement must handle these rows",
        }.get(check.get("source_mark"), "no codebook states this rule, so the values stay")
        return f"{rule_sentence(check)}, and {held} break that rule: {basis}"
    if check.get("source_mark") in CUT_SOURCES:
        handled = "a cleaning recipe step or a plan requirement must handle them"
    elif check.get("source_mark") == "codebook":
        handled = (
            "a codebook states this rule but the researcher has not confirmed it, so the values "
            "stay as a limit and are analysed both ways; only confirm_rule can make them change"
        )
    else:
        handled = (
            "no codebook or researcher states this rule, so the values stay and this is a finding"
        )
    if kind == "range":
        lo, hi = params.get("min"), params.get("max")
        if lo is not None and hi is not None:
            rule = f"from {_number(lo)} to {_number(hi)}"
        else:
            rule = f"at least {_number(lo)}" if lo is not None else f"at most {_number(hi)}"
        return f"{cols[0]} must lie {rule}, and {held} break that range: {handled}"
    if kind == "levels":
        allowed = params.get("allowed") or []
        rule = f"one of the levels {', '.join(map(str, allowed))}" if allowed else "a known level"
        return f"{cols[0]} must hold {rule}, and {held} hold another value: {handled}"
    if kind == "not_greater":
        return (
            f"{cols[0]} must not exceed {cols[1]}, and {held} break that rule: one of the two may "
            "be wrong in those rows"
        )
    if kind == "unique":
        return (
            f"{' and '.join(cols)} should name one row each, and {held} repeat an earlier row's "
            "value: the same record may be entered twice"
        )
    return f"{cols[0]} must not be missing, and {held} have no value"


def _anomaly_kind(check: dict[str, Any]) -> str:
    """The kind of a failing check. A failing rule only a model states is a finding, and a range or
    levels rule from a codebook waits for the researcher; a codebook rule of another kind names no
    value to cut, so it keeps its kind."""
    kind, mark = ANOMALY_KIND[check["kind"]], check.get("source_mark")
    if mark in CUT_SOURCES:
        return kind
    if mark == "codebook":
        return UNCONFIRMED_RULE if kind == "validity" else kind
    return PLAUSIBILITY


def _anomaly(check: dict[str, Any], run: dict[str, Any], min_cell: int) -> dict[str, Any]:
    kept = ("failing", "below", "above", "rows_checked")
    counts = {k: run[k] for k in kept if run.get(k) is not None}
    return {
        "id": f"check:{check['id']}",
        "kind": _anomaly_kind(check),
        "columns": list(check["columns"]),
        "counts": counts,
        "text": _check_text(check, run, min_cell),
        "source": "code",
    }


def fill_quality(
    quality: dict[str, Any], checks: list[dict[str, Any]], runs: dict[str, Any]
) -> dict[str, Any]:
    """The validity and consistency of each column from the runs of the checks that name it."""
    columns = {}
    for name, dims in quality["columns"].items():
        dims = dict(dims)
        for dim, kinds in _QUALITY_KINDS.items():
            seen = [
                runs[c["id"]]
                for c in checks
                if c["kind"] in kinds and name in c["columns"] and c["id"] in runs
            ]
            checked = sum(r["rows_checked"] for r in seen)
            if seen and checked:
                bad = sum(r["failing"] for r in seen)
                dims[dim] = {"value": round(1 - bad / checked, 4), "checked": checked}
        columns[name] = dims
    return {**quality, "columns": columns}


# -- the cleaned table ---------------------------------------------------------------------------


def recipe_steps(ws: Workspace) -> list[RecipeStep]:
    return [
        RecipeStep.model_validate(s) for s in (ws.get("cleaning_recipe") or {}).get("steps", [])
    ]


def recipe_of(ws: Workspace) -> TableRecipe:
    """The recipe of the workspace with the checks its steps may cite, for a ``tables.ask`` over
    the cleaned table."""
    return TableRecipe(
        steps=[s.model_dump(mode="json") for s in recipe_steps(ws)],
        checks=[c.model_dump(mode="json") for c in all_checks(ws)],
    )


def cleaned_card(ws: Workspace) -> dict[str, Any]:
    """The data card as the table the recipe leaves reads, with the counts of that table for the
    columns counted (``refresh_split``); the workspace keeps the card of the file as read."""
    return after_recipe(
        ws.get("data_card") or {},
        (ws.get("cleaning_recipe") or {}).get("steps", []),
        ws.get("pair_complete"),
        limits_of(ws).high_missing,
    )


def declared_codes(ws: Workspace, columns: Collection[str]) -> dict[str, list[str]]:
    """The codes the card of the cleaned table declares as no answer, for each of ``columns`` that
    has one: a word the recipe keeps as an answer is not one of them."""
    steps = (ws.get("cleaning_recipe") or {}).get("steps", [])
    card = after_recipe(ws.get("data_card") or {}, steps)
    codes = {}
    for v in card.get("variables", []):
        if v["name"] in columns:
            coded = [*v["missing_values"], *(x["value"] for x in v["values"] if x.get("missing"))]
            codes[v["name"]] = list(dict.fromkeys(coded))
    return {column: found for column, found in codes.items() if found}


def complete_counts(
    ctx: RunContext, ws: Workspace, recipe: TableRecipe, groups: list[list[str]], **more: Any
) -> dict[str, Any]:
    """The answer of the operation ``complete`` over the table ``recipe`` leaves, with every code
    the file declares as no answer counted as an empty cell."""
    named = {column for group in groups for column in group}
    codes = declared_codes(ws, named)
    return tables.ask_one(
        ctx, ws, PRIMARY, "complete", recipe, groups=groups, missing_codes=codes, **more
    )


def rules_out(check: dict[str, Any], value: str) -> bool:
    """Whether the range or levels rule of ``check`` excludes ``value``."""
    params = check.get("params") or {}
    if check["kind"] == "levels":
        return level_text(value) not in {level_text(v) for v in params.get("allowed", [])}
    if check["kind"] != "range":
        return False
    try:
        number = float(value)
    except ValueError:
        return False
    low, high = params.get("min"), params.get("max")
    return (low is not None and number < low) or (high is not None and number > high)


def rule_backs(ws: Workspace, column: str, value: str) -> bool:
    """Whether a standing range or levels rule on ``column`` with an authority to cut rules
    ``value`` out: only then may a suspect code be cut."""
    stored = ws.get("data_checks") or {}
    runs = stored.get("runs") or {}
    return any(
        c["id"] in runs
        and c.get("source_mark") in CUT_SOURCES
        and c["columns"] == [column]
        and rules_out(c, value)
        for c in stored.get("checks", [])
    )


def code_backed(ws: Workspace, column: str, anomaly: dict[str, Any]) -> bool:
    """Whether a suspect code may be cut: a confirmed rule rules it out, or the researcher said it
    is a missing value (``confirm_codes``)."""
    return code_answers(ws).get(anomaly["id"]) == CODE_MISSING or rule_backs(
        ws, column, str(anomaly.get("value"))
    )


def recipe_rules(ws: Workspace, steps: list[RecipeStep]) -> dict[str, dict[str, Any]]:
    """The rule of every check a step cuts by, as it stands now; a check that does not stand has
    none."""
    live = {c["id"]: c for c in (ws.get("data_checks") or {}).get("checks", [])}
    return {
        s.check_id: {k: live[s.check_id].get(k) for k in _RULE_KEYS}
        for s in steps
        if s.kind == "set_invalid_missing" and s.check_id in live
    }


def _put_back(ws: Workspace, mark: int, before: dict[str, Any]) -> None:
    """Every object written after ``mark`` holds its value of ``before`` again, as a new version."""
    for name in ws.written_since(mark):
        if ws.get(name) != before.get(name):
            put(ws, name, before.get(name), Actor.code)


def store_recipe(ctx: RunContext, ws: Workspace, steps: list[RecipeStep]) -> str | None:
    """Store ``steps`` as the recipe with the rules they cut by and the hash of the cleaned table,
    decide the split again and, when the cleaned table changed, screen it again. All or nothing:
    when a step cannot apply or the table cannot answer, every object is back as it was, so no step
    stands beside the numbers of the table before it; the reason comes back, or the error goes
    on."""
    mark, before = ws.put_mark(), {name: ws.get(name) for name in ws.names()}
    try:
        reason = _write_recipe(ctx, ws, steps)
    except Exception:
        _put_back(ws, mark, before)
        raise
    if reason is not None:
        _put_back(ws, mark, before)
    return reason


def _write_recipe(ctx: RunContext, ws: Workspace, steps: list[RecipeStep]) -> str | None:
    dumped = [s.model_dump(mode="json") for s in steps]
    checks = [c.model_dump(mode="json") for c in all_checks(ws)]
    # The table is read with the words the recipe keeps as answers, as every reader of the cleaned
    # table reads it; applying a kept-word step changes nothing, so the hash covers it once.
    words = kept_words_only(dumped)
    hashed = tables.ask_one(ctx, ws, PRIMARY, "recipe", words, steps=dumped, checks=checks)
    if "error" in hashed:
        return str(hashed["error"])
    before = ws.get("cleaning_recipe") or {}
    kept_before = kept_words(before.get("steps", []))
    kept_now = kept_words(dumped)
    put(
        ws,
        "cleaning_recipe",
        {
            "steps": dumped,
            "rules": recipe_rules(ws, steps),
            "hash": hashed["hash"],
            "replayed_hash": hashed["replayed_hash"],
            "steps_digest": digest(dumped),
            "rows": hashed["rows"],
        },
    )
    words_changed = {c for c in (*kept_before, *kept_now) if kept_before.get(c) != kept_now.get(c)}
    if words_changed:
        run_checks(ctx, ws, columns_changed=words_changed)
    if hashed["hash"] == before.get("hash"):
        return refresh_split(ctx, ws)
    return refresh_split_and_findings(ctx, ws)


def stale_steps(ws: Workspace) -> list[RecipeStep]:
    """The steps that cut by a rule other than the one they were written on: the check they cut by
    was replaced, changed or lost the researcher, or neither a confirmed rule nor the researcher's
    reading now backs the suspect code they cut."""
    stored = (ws.get("cleaning_recipe") or {}).get("rules") or {}
    steps = recipe_steps(ws)
    now = recipe_rules(ws, steps)
    by_id = {a["id"]: a for a in anomalies_of(ws)}
    stale = []
    for step in steps:
        if step.kind == "set_invalid_missing" and now.get(step.check_id or "") != stored.get(
            step.check_id or ""
        ):
            stale.append(step)
        cited = by_id.get(step.cites) or {}
        if (
            step.kind == "set_missing_codes"
            and cited.get("kind") == "suspect_code"
            and not code_backed(ws, step.column, cited)
        ):
            stale.append(step)
    return stale


def withdraw_stale_steps(ctx: RunContext, ws: Workspace) -> list[RecipeStep]:
    """Take the stale steps out of the recipe, so no value is cut by a rule that was not the one
    the step was checked against; their anomalies, if they still fail, wait for a new answer."""
    stale = stale_steps(ws)
    if stale:
        store_recipe(ctx, ws, [s for s in recipe_steps(ws) if s not in stale])
    return stale


# -- the split -----------------------------------------------------------------------------------


def split_unit(ws: Workspace) -> str | None:
    """The coarsest column that repeats a unit (the fewest units, the first by name on a tie);
    None when no column repeats. ``decide`` may keep a finer column whole when this one leaves
    too few units in a part."""
    return coarsest_unit(ws.get("repeated_units") or [])


def analysis_unit(ws: Workspace) -> str | None:
    """The column whose units an analysis must respect: the coarsest repeated column, named or
    found, with at least ``split_min_units`` units; None when none has that many. A found column
    with fewer units is a grouping and stays a gap of the data card; a named one with fewer has too
    few clusters for a cluster-robust error. It does not depend on how the split drew its parts."""
    return coarsest_unit(ws.get("repeated_units") or [], limits_of(ws).split_min_units)


def _working_outcome(ws: Workspace) -> list[str]:
    """The working outcome the split of an open case is drawn with. Once a split stands, the
    agent has read exploration rows on it: the outcome named afterwards never redraws it, so no
    row the agent read can turn into a confirmation row."""
    if not is_exploring(ws):
        return []
    stored = ws.get("split") or {}
    if stored.get("mask_digest") and "working_outcome" in stored:
        return list(stored["working_outcome"])
    outcome = outcome_column(ws)
    return [outcome] if outcome else []


def _drawn_outcomes(ws: Workspace) -> list[str]:
    """The outcomes whose values take no part in telling copies when the split is drawn: the
    working outcome in force when it was drawn, else the question map's, and in a closed case the
    outcome the researcher approved too."""
    return _working_outcome(ws) or question_outcomes(ws)


def split_inputs(ws: Workspace) -> dict[str, Any]:
    """What the split depends on; a stored split with other inputs is stale."""
    recipe = ws.get("cleaning_recipe") or {}
    return {
        "columns": _working_outcome(ws) or sorted(question_columns(ws)),
        "exploring": is_exploring(ws),
        "keeps_exploration": limits_of(ws).split_keeps_exploration,
        "recipe": recipe.get("hash"),
        "unit": split_unit(ws),
        "analysis_unit": analysis_unit(ws),
        "outcomes": sorted(_drawn_outcomes(ws)),
    }


def decide(
    ws: Workspace, n_rows: int, n_complete: int, arms: tuple[int, int] | None = None
) -> SplitDecision:
    limits = limits_of(ws)
    return decide_split(
        n_rows,
        n_complete,
        is_exploring(ws),
        limits.exploration_fraction,
        limits.reserve_fraction,
        limits.split_min_rows,
        limits.split_effect_size,
        limits.split_alpha,
        limits.split_power,
        ws.get("repeated_units") or [],
        limits.split_min_units,
        limits.min_cell,
        limits.split_keeps_exploration,
        arms,
        limits.split_target_effect,
        limits.split_min_exploration,
        limits.split_small_exploration,
    )


def lowered_share_line(
    decision: SplitDecision,
    arms: tuple[int, int],
    n_complete: int,
    limits: Any,
    arm_name: str | None = None,
) -> str:
    """The decided line that says the exploration share was lowered: the share, why (the smaller
    exposure group, named when its level is known, and the difference the confirming rows detect
    at the default share). The difference aimed at is the default level of the
    setting: the researcher has stated no threshold at this stage. It reads group sizes only."""
    default = float(decision.exploration_default or 0)
    share = min(arms) / sum(arms)
    rows = n_complete * (1 - default)
    at_default = normal_two_group_mde(
        rows * share, rows * (1 - share), limits.split_alpha, limits.split_power
    )
    kept = decision.fractions.get("exploration", 0.0)
    still = decision.mde is not None and decision.mde > limits.split_target_effect
    return (
        f"Exploration share: the agent took {kept:.0%} of the rows for exploration, not the "
        f"default {default:.0%}. The smaller exposure group"
        + (f" ({arm_name})" if arm_name else "")
        + f" has {min(arms)} rows in the whole table; at the default the rows "
        f"that confirm would detect a difference of {at_default:.2f} standard deviations or "
        f"more. You have not stated a threshold, so the default level of "
        f"{limits.split_target_effect:.2f} standard deviations is aimed at and the share was "
        f"lowered to keep rows for confirming (the lowest it goes is "
        f"{limits.split_min_exploration:.0%})"
        + (
            f"; even so they detect {decision.mde:.2f} or more, a limit the plan states"
            if still
            else ""
        )
        + "."
    )


def _recount_of(variables: dict[str, dict[str, Any]], changed: list[str]) -> dict[str, Any]:
    """What the operation ``complete`` recomputes for the columns the recipe changed: the
    statistics of a column whose card shows them, so a personal-data column stays without, and the
    rows of the levels a card lists. A level is asked by the name the card holds; the tokens of a
    multi-response column are not cells of the table."""
    held = [variables[c] for c in changed if c in variables]
    return {
        "statistics": [v["name"] for v in held if v["summary"].get("mean") is not None],
        "level_rows": {
            v["name"]: found
            for v in held
            if v.get("kind") != "multi_response" and (found := listed_levels(v))
        },
    }


def _population_levels(
    rows: list[dict[str, Any]], variables: dict[str, dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    """The levels that say who the question is about, per column of the cleaned table, with the
    delimiter of a column whose cells join several answers."""
    return {
        r["column"]: {
            "levels": r["levels"],
            "delimiter": held.get("delimiter") if held.get("kind") == "multi_response" else None,
        }
        for r in rows
        if r["kind"] == "population" and r.get("levels") and (held := variables.get(r["column"]))
    }


def refresh_split(ctx: RunContext, ws: Workspace) -> str | None:
    """Count the filled cells and the levels of the cleaned table for the columns of the question
    map and of the recipe, decide the split again and store it with the digest of its mask; the
    reason when the table could not answer. An open case's split stands from the table and its
    unit alone; a working outcome, once declared, draws it again with that column left out of the
    copies. With no column to count in a closed case, no counts of an earlier recipe stay."""
    working = _working_outcome(ws)
    columns = list(dict.fromkeys([*question_columns(ws), *working]))
    stepped = {s.column for s in recipe_steps(ws)} - set(columns)
    counted_columns = [*columns, *sorted(stepped)]
    if not counted_columns and not is_exploring(ws):
        if ws.get("pair_complete") is not None:
            put(ws, "pair_complete", None, Actor.code)
        return None
    rows = question_rows(ws)
    pairs = pairs_of(rows)
    groups = [
        working or complete_columns(ws),
        *([e, o, *covariates_of(rows, e, o)] for e, o in pairs),
        *([c] for c in counted_columns),
    ]
    steps = (ws.get("cleaning_recipe") or {}).get("steps", [])
    card = after_recipe(ws.get("data_card") or {}, steps)
    variables = {v["name"]: v for v in card.get("variables", [])}
    named = [c for c in columns if c in variables]
    counted = complete_counts(
        ctx,
        ws,
        recipe_of(ws),
        groups,
        # a number counts its rows, unless the cleaned table leaves it two levels
        per_level=[c for c in named if variables[c]["measure"] not in NUMERIC_MEASURES],
        two_level=[c for c in named if variables[c]["measure"] in NUMERIC_MEASURES],
        distinct=counted_columns,
        min_cell=limits_of(ws).min_cell,
        within=_population_levels(rows, variables),
        **_recount_of(variables, columns_recounted(steps, counted_columns)),
    )
    if "error" in counted:
        return str(counted["error"])
    n_rows, n_complete = counted["rows"], counted["complete"][0]
    by_pair = counted["complete"][1 : 1 + len(pairs)]
    held = [[e, o, n] for (e, o), n in zip(pairs, by_pair, strict=True)]
    filled = dict(zip(counted_columns, counted["complete"][1 + len(pairs) :], strict=True))
    put(
        ws,
        "pair_complete",
        {
            "rows": n_rows,
            "pairs": held,
            "columns": filled,
            "level_counts": counted.get("per_level", {}),
            "distinct": counted.get("distinct", {}),
            "statistics": counted.get("statistics", {}),
            "level_rows": counted.get("level_rows", {}),
            "population": counted.get("within", {}),
        },
        Actor.code,
    )
    if not columns and not is_exploring(ws):
        return None
    arms = (
        None
        if working
        else weakest_arms(sorted({e for e, _ in pairs}), variables, counted.get("per_level", {}))
    )
    decision = decide(ws, n_rows, n_complete, arms)
    sha = next(s["sha256"] for s in sources_of(ws) if s["id"] == PRIMARY)
    outcomes = _drawn_outcomes(ws)
    split = tables.ask_one(
        ctx,
        ws,
        PRIMARY,
        "complete",
        recipe_of(ws),
        groups=[working or columns],
        split={
            "seed_sha256": sha,
            "fractions": decision.fractions,
            "unit_column": decision.unit_column,
            "outcomes": outcomes,
            "copy_rule": COPY_RULE,
        },
    )
    if "error" in split:
        return str(split["error"])  # the unit column is not in the cleaned table, for one
    parts = {name: split["parts"].get(name, 0) for name in PART_LABELS}
    mask = split["mask_digest"]
    put(
        ws,
        "split",
        {
            **decision.model_dump(mode="json"),
            "n_rows": n_rows,
            "n_complete": n_complete,
            **({"arms": list(arms)} if arms else {}),
            "parts": parts,
            "mask_digest": mask,
            "overlap": split.get("overlap"),
            "outcomes": outcomes,
            "working_outcome": working,
            "copy_rule": COPY_RULE,
            # the sampling unit the draw kept whole (a row, with exact duplicates drawn together,
            # when no column is a unit), and how many rows repeat a covariate pattern: a fact for
            # the agent to weigh, since distinct ids make a shared pattern no proof of a copy
            "draw_unit": decision.unit_column or "row",
            "pattern_repeats": ((ws.get("profile") or {}).get(PRIMARY) or {}).get("duplicate_rows"),
            "analysis_unit": analysis_unit(ws),
            "inputs": split_inputs(ws),
        },
        Actor.code,
    )
    if arms and decision.exploration_default is not None:
        arm_name = weakest_arm_name(
            sorted({e for e, _ in pairs}),
            variables,
            counted.get("per_level", {}),
            listed_levels,
        )
        ws.note_decided(lowered_share_line(decision, arms, n_complete, limits_of(ws), arm_name))
    if any(
        is_exploring(ws) or reads_outcome(ws, c)
        for c in (ws.get("data_checks") or {}).get("checks", [])
    ):
        run_checks(ctx, ws)  # a check that reads an outcome with another column follows the split
    from logos_dataset import zero_counts  # it reads this module

    zero_counts.refresh(ctx, ws)
    table_profile.refresh(
        ctx,
        ws,
        recipe_of(ws),
        split_inputs(ws),
        {name: v.get("kind") for name, v in variables.items()},
        screen.no_value_names(list(variables.values())),
    )
    return None


# -- fitness -------------------------------------------------------------------------------------


def refresh_split_and_findings(ctx: RunContext, ws: Workspace, defer: bool = False) -> str | None:
    """Decide the split again and screen the cleaned table again; the reason when the table could
    not answer for the split. The findings of the last screening read a table or a question that
    no longer stands, so they are replaced whatever happens to the split. With ``defer`` the
    screening waits for the next reader (``screen.settle``), so two calls in a row screen once.

    The rules between the columns of the question are searched here too, unless the stage computes
    derived objects in the background: the derived screening searches them first
    (``mapping.SCREENING``), so the tool that changed the question does not wait for the table."""
    derivations = current_derivations()
    if not (defer and derivations is not None and derivations.background):
        refresh_cross_rules(ctx, ws)  # the rules that touch the columns of the question
    try:
        return refresh_split(ctx, ws)
    finally:
        if defer:
            screen.defer(ws)
        else:
            screen.refresh(ctx, ws)


def decision_of(split: dict[str, Any]) -> SplitDecision:
    keys = (
        "kind",
        "fractions",
        "sizes",
        "required_n",
        "mde",
        "exploration_default",
        "row_use",
        "reason",
        "code",
        "method",
        "unit_column",
    )
    return SplitDecision.model_validate({k: split.get(k) for k in keys if k in split})


def verdict(ws: Workspace) -> tuple[Fitness, list[str], list[str]] | None:
    """The code verdict with its reasons and rules; ``None`` until the question map, the split
    and the source attributes exist."""
    split, attributes = ws.get("split"), ws.get("source_attributes")
    rows = [
        {
            "kind": r["kind"],
            "coverage": r["coverage"],
            "column": r.get("column"),
            "coverage_by": r.get("coverage_by"),
        }
        for r in question_rows(ws)
    ]
    if not rows or split is None or attributes is None:
        return None
    return fitness(
        rows,
        attributes,
        ws.get("plan_requirements") or [],
        decision_of(split),
        repeated_of(ws.get("repeated_units"), dictionary_of(ws), analysis_unit(ws)),
        anomalies_of(ws),
        wide_failures(ws),
        incomplete_reason(ws.get("pair_complete") or {}, limits_of(ws)),
        [outcome_floor.limit_of(item) for item in outcome_floor.doubted(ws)],
    )


def time_claim(records: list[Decision], column: str) -> Claim:
    """When one column was fixed, from the record in force of its tier. Code cannot tell whether a
    passage speaks of time or fits the tier a model chose, so a passage is evidence for the
    researcher. A tier stays a proposal until the researcher confirms it; who stands behind it is
    in the record. A column no tier places is unknown, named after whoever said so
    (``ledger.unplaced``)."""
    found = ledger.in_force(records, COLUMN_TIME, column) or ledger.unplaced(records, column)
    return ledger.time_claim(found)


def timeline_of(ws: Workspace) -> Timeline | None:
    """The tier claim of every column of the dictionary; None before there is a dictionary."""
    rows = dictionary_of(ws)
    if not rows:
        return None
    records = ledger.held(ws)
    columns = {r["column"]: time_claim(records, r["column"]) for r in rows}
    return Timeline(
        tiers=list(TIME_TIERS),
        columns=columns,
        measurement_timing=ws.get("measurement_timing") or [],
    )


def drawn_confirmation_share(ws: Workspace) -> float | None:
    """The share of rows the draw put in the confirmation part: each row is drawn on its own, so
    the part holds about the planned share, not exactly. The planned share while no draw is
    stored."""
    split = ws.get("split") or {}
    parts, n_rows = split.get("parts") or {}, split.get("n_rows")
    if n_rows and parts.get("confirmation") is not None and parts["confirmation"] <= n_rows:
        return parts["confirmation"] / n_rows
    return (split.get("fractions") or {}).get("confirmation")


def pair_fitness_of(ws: Workspace) -> list[PairFitness]:
    """Fitness of mapped pairs, or fitness scoped to the leads of a still-open question."""
    limits = limits_of(ws)
    facts = pair_facts(ws)
    mapped = pair_fitness(facts, limits)
    if not is_exploring(ws):
        return mapped
    mapped_pairs = {(pair.exposure, pair.outcome) for pair in mapped}
    split = published_split(ws.get("split") or {}, limits.min_cell)
    exploration_n = (split.get("parts") or {}).get("exploration")
    timeline = timeline_of(ws)
    for lead in current_leads(ws):
        exposure, outcome = lead["column"], lead["target"]
        if (exposure, outcome) in mapped_pairs:
            continue
        timing = timeline.relative_time(outcome, exposure) if timeline else None
        mapped.append(
            exploratory_pair_fitness(
                exposure,
                outcome,
                lead["id"],
                lead["n"],
                exploration_n,
                replace(
                    facts,
                    question_map=[],
                    times={outcome: timing} if timing is not None else {},
                    timing_reference=exposure,
                ),
                limits,
            )
        )
    return mapped


def pair_facts(ws: Workspace) -> PairFacts:
    """What the dimensions of a pair read, from the workspace; a column whose order the researcher
    confirmed is in ``ordered``."""
    from logos_dataset import confirmations  # it reads this module

    counted = ws.get("pair_complete") or {}
    said_zero = outcome_floor.answers(ws)
    codes = code_answers(ws)
    return PairFacts(
        question_map=[
            {
                "kind": r["kind"],
                "coverage": r["coverage"],
                "coverage_by": r.get("coverage_by"),
                "column": r.get("column"),
            }
            for r in question_rows(ws)
        ],
        variables={v["name"]: v for v in cleaned_card(ws).get("variables", [])},
        complete={(e, o): n for e, o, n in counted.get("pairs", [])},
        level_counts=counted.get("level_counts", {}),
        n_rows=counted.get("rows"),
        confirmation_share=drawn_confirmation_share(ws),
        findings=[
            Finding.model_validate(
                with_code_answer(
                    with_zero_answer(f, said_zero.get((f["columns"] or [""])[0])),
                    codes.get(f["id"]),
                )
            )
            for f in findings_of(ws)
        ],
        attributes=ws.get("source_attributes") or {},
        repeated=ws.get("repeated_units") or [],
        time_columns=repeated_of(None, dictionary_of(ws))["time_columns"],
        analysis_unit=analysis_unit(ws),
        skipped_checks=screen.skipped_for_pairs(ws),
        read_clear=ws.get(screen.READ_CLEAR) or [],
        groupings=screen.groupings_of(ws),
        ordered=confirmations.confirmed_orders(ws),
        times=timeline.columns if (timeline := timeline_of(ws)) else {},
        timing_reference=next(
            (r["column"] for r in question_rows(ws) if r["kind"] == "exposure" and r["column"]),
            None,
        ),
    )


def repeated_of(
    units: list[dict[str, Any]] | None,
    dictionary: list[dict[str, Any]],
    cluster: str | None = None,
) -> dict[str, Any]:
    """Which columns repeat a unit, which columns carry time, and ``cluster``, the column the
    analyses cluster by (``analysis_unit``; None when none has enough units): column names and
    counts only. A time axis says whether an exposure could have changed a column, not when it was
    measured, so only a date column carries time."""
    time_columns = [r["column"] for r in dictionary if r.get("type") == "date"]
    return {"units": list(units or []), "time_columns": time_columns, "cluster": cluster}
