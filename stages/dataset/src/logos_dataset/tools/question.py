"""The question tools: propose questions from the dictionary, map the question to columns, and
define the outcome.

Counts, the order among equals and leakage flags come from code. A model names the requirements,
the columns and their coverage, and says whether a question matches the objective; it never writes
a number."""

from __future__ import annotations

import re
from typing import Any, Literal

from logos_contract.actions import ActionGroup, ActionType
from logos_contract.artifacts import AccessRecord, DataCard
from logos_engine import Tool
from logos_engine.context import RunContext
from logos_engine.harness import Actor, HarnessTool, answered_by, current_workspace
from logos_tables.quality import names_small
from logos_tables.split import EXPLORATION, PART_NAMES
from pydantic import BaseModel, Field

from logos_dataset import derived, population, propose, screen, tables
from logos_dataset.card import listed_levels
from logos_dataset.case import read_case
from logos_dataset.data.recipe import UNPLACED_PREFIX, PlanRequirement
from logos_dataset.prompts import with_lead_feedback
from logos_dataset.tools.common import (
    already_cut,
    cut_columns,
    key_columns,
    refuse,
    unknown_columns,
)
from logos_dataset.workspace import (
    PRIMARY,
    card_shown,
    declared_outcomes,
    dictionary_of,
    is_exploring,
    limits_of,
    outcome_column,
    population_counts,
    put,
    question_rows,
    variable_shown,
)

PROPOSE_QUESTIONS = ActionType(name="dataset.propose_questions", group=ActionGroup.content_judgment)
MAP_QUESTION = ActionType(name="dataset.map_question", group=ActionGroup.object_drafting)
DEFINE_OUTCOME = "dataset.define_outcome"

_ROLE_OF_KIND = {
    "exposure": "exposure",
    "outcome": "outcome",
    "covariate": "covariate",
    "population": "filter",
}
#: The requirements whose columns a recipe never cuts.
QUESTION_KINDS = ("exposure", "outcome")
_COUNTS = AccessRecord(
    actor="code", what="complete-case counts of proposed questions", rows="all"
).model_dump(mode="json")


# -- propose_questions -------------------------------------------------------------------------


class ProposeArgs(BaseModel):
    notes: str = Field("", description="What the questions should take into account.")


def _propose_questions(ctx: RunContext, args: ProposeArgs) -> dict[str, Any]:
    ws = current_workspace()
    if not is_exploring(ws):
        return refuse("this run has its own question; there is nothing to propose")
    if (ws.get("outcome") or {}).get("question_id"):
        # proposing renumbers the questions, and the chosen outcome names one by its number
        return refuse("a question is already chosen; proposing again would renumber it")
    # as a model reads it: the concerns of a question print the counts the card shows
    card = DataCard.model_validate(card_shown(ws, ws.get("data_card")))
    meanings = {r["column"]: r.get("meaning") for r in dictionary_of(ws)}
    for variable in card.variables:  # a model reads the meaning the dictionary holds now
        variable.description = meanings.get(variable.name) or variable.description
    case = read_case(ctx)
    accepted, log = propose.ask_questions(ctx, card, case, with_lead_feedback(args.notes, ctx))
    if not accepted:
        return refuse("no research question could be written in variables of this dataset")
    groups = [list(q["variables"]) for q in accepted]
    recipe = derived.recipe_of(ws)
    answer = derived.complete_counts(ctx, ws, recipe, groups)
    if "error" in answer:
        return refuse(f"the cleaned table cannot be built: {answer['error']}")
    objective = (ws.get("intent") or {}).get("objective")
    final = propose.rank_questions(card, accepted, answer["complete"], objective)
    min_cell = limits_of(ws).min_cell
    for item in final:  # what is stored reaches the agent, the brief and its Markdown
        if names_small(item["n_complete"], answer["rows"], min_cell):
            item["n_complete"] = None
    put(
        ws,
        "questions",
        {"objective": objective, "questions": final, "access": [_COUNTS], "log": log},
    )
    return {
        "questions": [
            {k: q.get(k) for k in ("id", "text", "variables", "n_complete", "concerns")}
            for q in final
        ]
    }


# -- map_question ------------------------------------------------------------------------------


class Requirement(BaseModel):
    label: str = Field(min_length=1, description="What the question needs, in a few words.")
    kind: Literal["population", "exposure", "outcome", "covariate"]
    columns: list[str] = Field(
        default_factory=list, description="Dictionary columns that cover it; none for a gap."
    )
    coverage: Literal["exact", "proxy", "derived", "gap"]
    levels: list[str] = Field(
        default_factory=list,
        description="For a population or an exposure with one column: the labels of that column "
        "this requirement uses, spelled as the data card lists them. A population says who the "
        "question is about with them.",
    )
    note: str = ""


class MapArgs(BaseModel):
    question: str = Field(min_length=12)
    requirements: list[Requirement] = Field(min_length=1)


def _levels_refusal(r: Requirement, listed: dict[str, list[str]], outcomes: set[str]) -> str | None:
    """Why the levels of a requirement cannot stand: only a label the data card lists is one, and
    the refusal hands the real labels back so the model can name them."""
    if r.levels and r.kind not in ("population", "exposure"):
        return f"{r.label}: only a population or an exposure requirement names levels"
    if r.kind == "population" and r.coverage in ("exact", "derived") and not r.levels:
        return (
            f"{r.label}: an exact or derived population says who it is: give the levels of its "
            "column, or mark it a proxy or a gap"
        )
    if not r.levels:
        return None
    if len(r.columns) != 1:
        return f"{r.label}: levels belong to one column: name one column for this requirement"
    column = r.columns[0]
    if r.kind == "population" and column in outcomes:
        return f"{r.label}: the outcome {column} cannot say who the question is about"
    real = listed.get(column) or []
    if not real:
        return f"{r.label}: {column} lists no levels on the data card, so none can be named"
    if absent := [v for v in r.levels if v not in real]:
        return (
            f"{r.label}: {column} does not hold {', '.join(absent)}; its levels are: "
            f"{', '.join(real)}"
        )
    if r.kind == "exposure" and r.coverage == "exact" and (unplaced := _unplaced(r, real)):
        return (
            f"{r.label}: {column} also holds {', '.join(unplaced)}, which the question does not "
            "name, so the column is not an exact cover: mark it derived, which records the levels "
            "nobody has placed as a plan requirement"
        )
    return None


def _unplaced(r: Requirement, real: list[str]) -> list[str]:
    """The levels of the column that the levels of the requirement do not name."""
    return [v for v in real if v not in r.levels]


def _store_unplaced(ws: Any, args: MapArgs, listed: dict[str, list[str]]) -> None:
    """One plan requirement for each derived exposure whose column holds levels the question does
    not name, replacing those of an earlier map: the recode is a decision nobody has made."""
    stored = [
        p
        for p in ws.get("plan_requirements") or []
        if not str(p.get("anomaly_id")).startswith(UNPLACED_PREFIX)
    ]
    for r in args.requirements:
        if r.kind != "exposure" or r.coverage != "derived" or not r.levels or len(r.columns) != 1:
            continue
        column = r.columns[0]
        if left := _unplaced(r, listed.get(column) or []):
            stored.append(
                PlanRequirement(
                    column=column,
                    what=f"place {', '.join(left)} of {column}: the question does not name them",
                    reason=(
                        "the column is recoded for this question and these levels fit none of "
                        "the levels it names"
                    ),
                    anomaly_id=f"{UNPLACED_PREFIX}{column}",
                ).model_dump()
            )
    if stored != list(ws.get("plan_requirements") or []):
        put(ws, "plan_requirements", stored, Actor.agent)


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _question_refusal(ws: Any, question: str) -> str | None:
    """The researcher's own question is mapped as the researcher wrote it: a question in other
    words would map other columns, and the stage would answer a question nobody asked. Case,
    spacing and punctuation do not count."""
    own = (ws.get("intent") or {}).get("objective")
    if is_exploring(ws) or not own or _words(question) == _words(own):
        return None
    return f"this run has its own question; map it as the researcher wrote it: {own}"


def _map_refusal(ws: Any, args: MapArgs) -> str | None:
    if reason := _question_refusal(ws, args.question):
        return reason
    labels = [r.label for r in args.requirements]
    if repeated := sorted({x for x in labels if labels.count(x) > 1}):
        return f"requirement labels must be distinct; repeated: {', '.join(repeated)}"
    defining = [
        c for r in args.requirements if r.kind == "population" and r.levels for c in r.columns
    ]
    if twice := sorted({c for c in defining if defining.count(c) > 1}):
        return f"a column defines the population once; named more than once: {', '.join(twice)}"
    cut = cut_columns(ws)
    listed = {v["name"]: listed_levels(v) for v in derived.cleaned_card(ws).get("variables", [])}
    outcomes = {c for r in args.requirements if r.kind == "outcome" for c in r.columns}
    if chosen := outcome_column(ws):
        outcomes.add(chosen)
    for r in args.requirements:
        if r.coverage == "gap" and r.columns:
            return f"{r.label}: a gap has no column"
        if r.coverage != "gap" and not r.columns:
            return f"{r.label}: name the columns that cover it, or mark it a gap"
        if absent := unknown_columns(ws, r.columns):
            return f"{r.label}: these columns are not in the dictionary: {', '.join(absent)}"
        if r.kind in ("exposure", "outcome") and (hit := cut & set(r.columns)):
            return already_cut(hit)
        if reason := _levels_refusal(r, listed, outcomes):
            return reason
    return None


def _roles_of_map(mapped: list[tuple[str, str]]) -> dict[str, str]:
    """The role each mapped column takes; a question role wins over any other requirement."""
    roles: dict[str, str] = {}
    for kind, column in mapped:
        if column not in roles or kind in QUESTION_KINDS:
            roles[column] = _ROLE_OF_KIND[kind]
    return roles


def _set_map_roles(ws: Any, roles: dict[str, str], given_before: dict[str, str]) -> None:
    """Every mapped column takes the role of its requirement and a column the map no longer names
    loses the role the map gave it. A key stays a key and the chosen outcome stays the outcome."""
    chosen = outcome_column(ws)
    dictionary, changed = [], False
    for row in dictionary_of(ws):
        column, held = row["column"], row.get("role")
        role = roles.get(column) or ("other" if given_before.get(column) == held else held)
        if role != held and held != "key" and column != chosen:
            row = {**row, "role": role, "source_marks": {**row["source_marks"], "role": "model"}}
            changed = True
        dictionary.append(row)
    if changed:
        put(ws, "dictionary", dictionary)


def _population_counts(ws: Any, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """What code counted for each population the map names by its levels, for the agent to read."""
    found = []
    for r in rows:
        counted = population_counts(ws, r)
        if r["kind"] == "population" and counted:
            found.append(
                {
                    "requirement": r["requirement"],
                    "column": r["column"],
                    "levels": r["levels"],
                    "rows": counted["n_population"],
                    "complete": counted["n_population_complete"],
                    "of_rows": counted["n_table"],
                }
            )
    return found


def set_population(ws: Any) -> None:
    """Give the map the population row the researcher's answer says, in place of every population
    row a model wrote: the answer was given for the columns the question offers now, or it is not
    used. A column and its levels make an exact population; everyone in the table leaves no
    population row: nothing narrows the question, and no requirement is left uncovered."""
    answer = ws.get(population.ANSWER)
    rows = question_rows(ws)
    if not rows or not population.asked(ws):
        return
    by = answer["by"]
    kept = [r for r in rows if r["kind"] != "population"]
    if answer["column"] is not None:
        kept.append(
            {
                "question": rows[0]["question"],
                "kind": "population",
                "coverage_by": by,
                "requirement": "who the question is about",
                "coverage": "exact",
                "note": "",
                "column": answer["column"],
                "levels": answer["levels"],
            }
        )
    put(ws, "question_map", kept, Actor.user if by == "researcher" else Actor.code)


def record_population(ctx: RunContext, ws: Any, answer: dict[str, Any]) -> None:
    """Store the answer to who the question is about and put it in the map, with the roles and the
    split that follow from the map."""
    given_before = _roles_of_map(
        [(r["kind"], r["column"]) for r in question_rows(ws) if r.get("column")]
    )
    put(ws, population.ANSWER, answer, Actor.user if answer["by"] == "researcher" else Actor.code)
    set_population(ws)
    roles = _roles_of_map([(r["kind"], r["column"]) for r in question_rows(ws) if r.get("column")])
    _set_map_roles(ws, roles, given_before)
    derived.refresh_split_and_findings(ctx, ws, defer=True)


def _map_question(ctx: RunContext, args: MapArgs) -> dict[str, Any]:
    ws = current_workspace()
    if reason := _map_refusal(ws, args):
        return refuse(reason)
    given_before = _roles_of_map(
        [(r["kind"], r["column"]) for r in question_rows(ws) if r.get("column")]
    )
    rows = []
    for r in args.requirements:
        base = {
            "question": args.question.strip(),
            "requirement": r.label,
            "kind": r.kind,
            "coverage": r.coverage,
            "coverage_by": answered_by(),
            "note": r.note,
        }
        if not r.columns:
            rows.append({**base, "column": None})
        for column in r.columns:
            rows.append({**base, "column": column, **({"levels": r.levels} if r.levels else {})})
    put(ws, "question_map", rows)
    set_population(ws)  # an answer given for these very columns replaces the model's row
    rows = question_rows(ws)
    _store_unplaced(
        ws,
        args,
        {v["name"]: listed_levels(v) for v in derived.cleaned_card(ws).get("variables", [])},
    )
    roles = _roles_of_map([(r["kind"], r["column"]) for r in rows if r.get("column")])
    _set_map_roles(ws, roles, given_before)
    derived.refresh_split_and_findings(ctx, ws, defer=True)
    split = ws.get("split") or {}
    population = _population_counts(ws, rows)
    return {
        "ok": True,
        "rows": len(rows),
        "split": split.get("kind"),
        "split_reason": split.get("reason"),
        **({"population": population} if population else {}),
    }


# -- define_outcome ----------------------------------------------------------------------------


class OutcomeArgs(BaseModel):
    question_id: str | None = Field(
        None, description="The chosen question, when questions were proposed; otherwise none."
    )
    column: str = Field(description="The outcome column of the dictionary.")


_LEAKAGE_NOT_JUDGED = (
    "leakage flags are not judged yet: they read the exploration rows only, and no split leaves "
    "such rows"
)


def _define_outcome(ctx: RunContext, args: OutcomeArgs) -> dict[str, Any]:
    ws = current_workspace()
    if reason := outcome_refusal(ws, args.model_dump()):
        return refuse(reason)
    # as a model reads it: a concern is stored in the outcome and prints the counts the card shows
    card = DataCard.model_validate(card_shown(ws, ws.get("data_card")))
    concerns = card.concerns(args.column, as_outcome=True)
    # a key identifies rows and so predicts anything: it is not screened. A key is a column code
    # found to be an identifier or one the researcher confirmed, never a role a model typed.
    keys = key_columns(ws)
    screened = [r["column"] for r in dictionary_of(ws) if r["column"] not in keys]
    # a column is flagged from the exploration rows only, as the screening reads them; with no
    # split yet, or none that leaves exploration rows, nothing is read and the flags are not judged
    rows = screen.exploration_rows(ws, declared_outcomes(ws))
    judged = rows is not None and bool(rows["fractions"].get(PART_NAMES[EXPLORATION]))
    found: dict[str, Any] = {"flags": []}
    if judged:
        found = tables.ask_one(
            ctx,
            ws,
            PRIMARY,
            "leakage",
            derived.recipe_of(ws),
            outcome=args.column,
            threshold=limits_of(ws).leakage_threshold,
            columns=screened,
            rows=rows,
        )
    if "error" in found:
        return refuse(f"the cleaned table cannot be built: {found['error']}")
    put(
        ws,
        "outcome",
        {"column": args.column, "question_id": args.question_id, "concerns": concerns},
        Actor.agent,
    )
    dictionary = [
        {**r, "role": "outcome", "source_marks": {**r["source_marks"], "role": "model"}}
        if r["column"] == args.column
        else r
        for r in dictionary_of(ws)
    ]
    put(ws, "dictionary", dictionary)
    flags = found["flags"]
    put(ws, "leakage", {"outcome": args.column, "flags": flags, "judged": judged}, Actor.code)
    derived.refresh_split_and_findings(ctx, ws, defer=True)
    answer = {"ok": True, "outcome": args.column, "concerns": concerns}
    if judged:
        return {**answer, "leakage_flags": flags}
    return {**answer, "leakage_flags": None, "leakage_note": _LEAKAGE_NOT_JUDGED}


def _describe_outcome(args: OutcomeArgs) -> str:
    """The column the researcher is asked to fix as the outcome: what it holds, who wrote that, and
    its filled rows as the card shows them. The meaning of a column can be a model's reading."""
    ws = current_workspace()
    variables = (ws.get("data_card") or {}).get("variables") or []
    variable = next((v for v in variables if v["name"] == args.column), None)
    if variable is None:
        return f"The column {args.column}."
    row = next((r for r in dictionary_of(ws) if r["column"] == args.column), {})
    proposed = (ws.get("questions") or {}).get("questions", [])
    asked = next((q["text"] for q in proposed if q["id"] == args.question_id), None)
    parts = [f"For the question: {asked}"] if asked else []
    if meaning := str(row.get("meaning") or "").strip():
        by_model = (row.get("source_marks") or {}).get("meaning") == "model"
        reader = " (the assistant's reading)" if by_model else ""
        parts.append(f"{args.column}: {meaning}{reader}")
    else:
        parts.append(args.column)
    summary = variable_shown(variable, limits_of(ws).min_cell)["summary"]
    filled, empty = summary.get("n_valid"), summary.get("n_missing")
    parts.append(
        "Too few rows are filled or empty to show the count."
        if filled is None or empty is None
        else f"Filled in {filled} of {filled + empty} rows."
    )
    return " ".join(parts)


def outcome_refusal(ws: Any, args: dict[str, Any]) -> str | None:
    """Why an outcome cannot be defined; the guard asks it before the researcher is asked."""
    column, question_id = args.get("column"), args.get("question_id")
    if unknown_columns(ws, [column]):
        return f"{column} is not in the dictionary"
    if column in cut_columns(ws):
        return already_cut([column])
    if is_exploring(ws):
        proposed = {q["id"] for q in (ws.get("questions") or {}).get("questions", [])}
        if question_id not in proposed:
            return f"choose a proposed question: {', '.join(sorted(proposed)) or 'none proposed'}"
        chosen = next(q for q in (ws.get("questions") or {})["questions"] if q["id"] == question_id)
        if column not in chosen["variables"]:
            return f"{column} is not a variable of {question_id}; choose one of its variables"
    elif question_id is not None:
        return "this run has its own question; leave question_id empty"
    if question_rows(ws) and column not in {
        r["column"] for r in question_rows(ws) if r["kind"] == "outcome"
    }:
        return f"{column} is not an outcome column of the question map; map the question first"
    return None


def question_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "propose_questions",
                "Propose research questions in exact column names (a model call over the data "
                "card). Counts of complete rows and concerns come from code. Use it after the "
                "columns have meanings.",
                ProposeArgs,
                _propose_questions,
                mutates=True,
            ),
            PROPOSE_QUESTIONS.name,
        ),
        HarnessTool(
            Tool(
                "map_question",
                "Map the question to its requirements (population, exposure, outcome, covariate) "
                "and the dictionary columns that cover each, with coverage exact, proxy, derived "
                "or gap. Columns get their role from the requirement. Code decides the split "
                "again.",
                MapArgs,
                _map_question,
                mutates=True,
            ),
            MAP_QUESTION.name,
            defers=True,
        ),
        HarnessTool(
            Tool(
                "define_outcome",
                "Define the outcome column (and the chosen question when questions were "
                "proposed). The researcher approves it. Code then flags columns that predict the "
                "outcome almost perfectly, without any effect size.",
                OutcomeArgs,
                _define_outcome,
                mutates=True,
            ),
            DEFINE_OUTCOME,
            describe=_describe_outcome,
            defers=True,
        ),
    ]
