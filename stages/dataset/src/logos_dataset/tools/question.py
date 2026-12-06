"""The question tools: propose questions from the dictionary, map the question to columns, and
define the outcome.

Counts, the order among equals and leakage flags come from code. A model names the requirements,
the columns and their coverage, and says whether a question matches the objective; it never writes
a number."""

from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from logos_contract.actions import ActionGroup, ActionType
from logos_contract.artifacts import AccessRecord, DataCard
from logos_contract.handoff import QuestionReading
from logos_engine import Tool
from logos_engine.answering import under_answer
from logos_engine.context import AskOption, RunContext
from logos_engine.harness import (
    Actor,
    HarnessTool,
    Workspace,
    answer_ref,
    answered_by,
    current_workspace,
    keep_answer,
)
from logos_engine.harness.alternatives import (
    ALTERNATIVES_MAX,
    chosen_key,
    options_of,
    plain_words,
)
from logos_engine.harness.tool_rules import (
    ToolRule,
    accepted,
    describe,
    observation,
    violations,
)
from logos_tables.quality import names_small
from logos_tables.split import EXPLORATION, PART_NAMES
from pydantic import BaseModel, Field

from logos_dataset import derived, ledger, population, propose, screen, tables
from logos_dataset.card import listed_levels
from logos_dataset.case import OUTCOME_TOPIC, earlier_outcome_of, read_case
from logos_dataset.data.recipe import UNPLACED_PREFIX, PlanRequirement
from logos_dataset.prompts import with_lead_feedback
from logos_dataset.tools.common import (
    already_cut,
    cut_columns,
    enum_of,
    key_columns,
    on,
    refuse,
    unknown_columns,
)
from logos_dataset.tools.fitness import role_row
from logos_dataset.tools.roles import own_roles
from logos_dataset.workspace import (
    PRIMARY,
    card_shown,
    dictionary_of,
    is_exploring,
    limits_of,
    outcome_column,
    population_counts,
    put,
    question_rows,
    seeks_research_question,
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


_PROPOSE_SUMMARY = (
    "Propose research questions in exact column names (a model call over the data card). Counts of "
    "complete rows and concerns come from code. Use it after the columns have meanings."
)
_PROPOSE_EXAMPLE = 'propose_questions(notes="the researcher cares about pay and experience")'


def _own_question(ws: Workspace) -> str | None:
    if seeks_research_question(ws):
        return None
    return "map the brief first so the stage knows whether it states a question or gives a goal"


def _not_chosen(ws: Workspace) -> str | None:
    if (ws.get("outcome") or {}).get("question_id"):
        # proposing renumbers the questions, and the chosen outcome names one by its number
        return "a question is already chosen; proposing again would renumber it"
    return None


PROPOSE_RULES = (
    ToolRule(
        "Propose candidates when the researcher gave a goal and left the question open.",
        _own_question,
        "map the question of the researcher with map_question",
    ),
    ToolRule(
        "Questions are not proposed again once one is chosen: proposing renumbers them.",
        _not_chosen,
        "keep the chosen question, or ask the researcher to choose again",
    ),
)


def _propose_schema(ws: Workspace) -> dict[str, Any]:
    return ProposeArgs.model_json_schema()


def _propose_questions(ctx: RunContext, raw: Any) -> dict[str, Any]:
    args = raw if isinstance(raw, ProposeArgs) else ProposeArgs.model_validate(raw)
    ws = current_workspace()
    if found := violations(PROPOSE_RULES, ws):
        return observation(found)
    # as a model reads it: the concerns of a question print the counts the card shows
    card = DataCard.model_validate(card_shown(ws, ws.get("data_card")))
    meanings = {r["column"]: r.get("meaning") for r in dictionary_of(ws)}
    for variable in card.variables:  # a model reads the meaning the dictionary holds now
        variable.description = meanings.get(variable.name) or variable.description
    case = read_case(ctx)
    asked, log = propose.ask_questions(ctx, card, case, with_lead_feedback(args.notes, ctx))
    if not asked:
        return refuse("no research question could be written in variables of this dataset")
    groups = [list(q["variables"]) for q in asked]
    recipe = derived.recipe_of(ws)
    answer = derived.complete_counts(ctx, ws, recipe, groups)
    if "error" in answer:
        return refuse(f"the cleaned table cannot be built: {answer['error']}")
    objective = (ws.get("intent") or {}).get("objective")
    final = propose.rank_questions(card, asked, answer["complete"], objective)
    min_cell = limits_of(ws).min_cell
    for item in final:  # what is stored reaches the agent, the brief and its Markdown
        if names_small(item["n_complete"], answer["rows"], min_cell):
            item["n_complete"] = None
    put(
        ws,
        "questions",
        {"objective": objective, "questions": final, "access": [_COUNTS], "log": log},
    )
    return accepted(
        questions=[
            {k: q.get(k) for k in ("id", "text", "variables", "n_complete", "concerns")}
            for q in final
        ]
    )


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
        description="For a population, an exposure or an outcome with one column: the labels of "
        "that column this requirement uses, spelled as the data card lists them. An outcome names "
        "the levels the question compares; a level it leaves out is recorded as a decision for "
        "the plan, never dropped from the table here. A population says who the "
        "question is about with them. A population requirement is for a part of the rows: when "
        "every row of the table is one of the people the question names, write none, and never "
        "name an identifier as its column.",
    )
    note: str = ""


class MapArgs(BaseModel):
    question: str = Field(min_length=12, description="The working question mapped to this table.")
    input_kind: Literal["goal", "question", "claim"] | None = Field(
        default=None, description="What the researcher stated in their own words, if clear."
    )
    reason: str = Field(default="", description="Why this reading fits their words and the table.")
    requirements: list[Requirement] = Field(min_length=1)


def _unplaced(r: Requirement, real: list[str]) -> list[str]:
    """The levels of the column that the levels of the requirement do not name."""
    return [v for v in real if v not in r.levels]


def _store_unplaced(ws: Any, args: MapArgs, listed: dict[str, list[str]]) -> None:
    """One plan requirement for each derived exposure or outcome whose column holds levels the
    question does not name, replacing those of an earlier map: the recode, or which rows a
    comparison of outcome levels keeps, is a decision nobody has made."""
    stored = [
        p
        for p in ws.get("plan_requirements") or []
        if not str(p.get("anomaly_id")).startswith(UNPLACED_PREFIX)
    ]
    for r in args.requirements:
        if (
            r.kind not in ("exposure", "outcome")
            or r.coverage != "derived"
            or not r.levels
            or len(r.columns) != 1
        ):
            continue
        column = r.columns[0]
        if left := _unplaced(r, listed.get(column) or []):
            stored.append(
                PlanRequirement(
                    column=column,
                    what=(
                        f"the question names {', '.join(r.levels)} of {column} and not "
                        f"{', '.join(left)}: decide whether those rows are compared against it "
                        "or left out"
                    ),
                    reason=(
                        "the column is recoded for this question and these levels fit none of "
                        "the levels it names"
                    ),
                    anomaly_id=f"{UNPLACED_PREFIX}{column}",
                ).model_dump()
            )
    if stored != list(ws.get("plan_requirements") or []):
        put(ws, "plan_requirements", stored, Actor.agent)


_MAP_SUMMARY = (
    "Say whether the brief states a goal, question or claim. Map a working question to its "
    "requirements (population, exposure, outcome, covariate) and the "
    "dictionary columns that cover each, with coverage exact, proxy, derived or gap. Columns get "
    "their role from the requirement. Code decides the split again."
)
_MAP_EXAMPLE = (
    'map_question(question="Is more experience linked to higher pay among developers?", '
    'requirements=[{"label": "pay", "kind": "outcome", "columns": ["ConvertedCompYearly"], '
    '"coverage": "exact"}, {"label": "experience", "kind": "exposure", "columns": '
    '["YearsCodePro"], "coverage": "exact"}])'
)


def _listed(ws: Any) -> dict[str, list[str]]:
    """The levels the cleaned card lists, per column."""
    return {v["name"]: listed_levels(v) for v in derived.cleaned_card(ws).get("variables", [])}


@dataclass
class _Map:
    ws: Workspace
    args: MapArgs

    @property
    def listed(self) -> dict[str, list[str]]:
        return _listed(self.ws)

    @property
    def outcomes(self) -> set[str]:
        found = {c for r in self.args.requirements if r.kind == "outcome" for c in r.columns}
        if chosen := outcome_column(self.ws):
            found.add(chosen)
        return found

    def first(self, problem: Callable[[Requirement], str | None]) -> str | None:
        return next((p for r in self.args.requirements if (p := problem(r))), None)


def _distinct(call: _Map) -> str | None:
    labels = [r.label for r in call.args.requirements]
    if repeated := sorted({x for x in labels if labels.count(x) > 1}):
        return f"requirement labels must be distinct; repeated: {', '.join(repeated)}"
    return None


def _defines_once(call: _Map) -> str | None:
    defining = [
        c for r in call.args.requirements if r.kind == "population" and r.levels for c in r.columns
    ]
    if twice := sorted({c for c in defining if defining.count(c) > 1}):
        return f"a column defines the population once; named more than once: {', '.join(twice)}"
    return None


def _gap_has_no_column(call: _Map) -> str | None:
    return call.first(
        lambda r: f"{r.label}: a gap has no column" if r.coverage == "gap" and r.columns else None
    )


def _population_names_rows(call: _Map) -> str | None:
    """A population with a column and no levels is a guess that names no rows. It stands only
    while code has a question for the researcher that will name them (a column lists a label from
    the question); with no such column nobody can confirm it, and the plan would state a
    difference from the question that no filter can mend."""
    if population.offers(call.ws):
        return None
    return call.first(
        lambda r: (
            f"{r.label}: no column lists a label that says who the question is about, so "
            f"{', '.join(r.columns)} names no rows: mark the population a gap with no column, "
            "or write no population requirement when every row of the table is one of them"
            if r.kind == "population" and r.columns and not r.levels
            else None
        )
    )


def _cover_named(call: _Map) -> str | None:
    return call.first(
        lambda r: (
            f"{r.label}: name the columns that cover it, or mark it a gap"
            if r.coverage != "gap" and not r.columns
            else None
        )
    )


def _columns_known(call: _Map) -> str | None:
    def problem(r: Requirement) -> str | None:
        if absent := unknown_columns(call.ws, r.columns):
            return f"{r.label}: these columns are not in the dictionary: {', '.join(absent)}"
        return None

    return call.first(problem)


def _question_columns_whole(call: _Map) -> str | None:
    cut = cut_columns(call.ws)
    return call.first(
        lambda r: (
            already_cut(hit)
            if r.kind in ("exposure", "outcome") and (hit := cut & set(r.columns))
            else None
        )
    )


def _levels_where_allowed(
    r: Requirement, listed: dict[str, list[str]], outcomes: set[str]
) -> str | None:
    if r.levels and r.kind == "covariate":
        return f"{r.label}: a covariate names no levels: it is adjusted for whole"
    return None


def _population_says_who(
    r: Requirement, listed: dict[str, list[str]], outcomes: set[str]
) -> str | None:
    if r.kind == "population" and r.coverage in ("exact", "derived") and not r.levels:
        return (
            f"{r.label}: an exact or derived population says who it is: give the levels of its "
            "column, or mark it a proxy or a gap; when every row of the table is one of the "
            "people the question names, write no population requirement"
        )
    return None


def _population_restricts_rows(
    r: Requirement, listed: dict[str, list[str]], outcomes: set[str]
) -> str | None:
    """A population that names every level the cleaned table holds for its column keeps every row,
    so it says nothing about who the question is about and no filter could follow from it."""
    real = (listed.get(r.columns[0]) or []) if len(r.columns) == 1 else []
    if r.kind == "population" and r.levels and real and set(real) <= set(r.levels):
        return (
            f"{r.label}: {r.columns[0]} holds only {', '.join(real)}, so these levels keep every "
            "row of the table: write no population requirement when every row of the table is "
            "one of the people the question names"
        )
    return None


def _levels_of_one_column(
    r: Requirement, listed: dict[str, list[str]], outcomes: set[str]
) -> str | None:
    if r.levels and len(r.columns) != 1:
        return f"{r.label}: levels belong to one column: name one column for this requirement"
    return None


def _outcome_not_population(
    r: Requirement, listed: dict[str, list[str]], outcomes: set[str]
) -> str | None:
    if r.levels and len(r.columns) == 1 and r.kind == "population" and r.columns[0] in outcomes:
        return f"{r.label}: the outcome {r.columns[0]} cannot say who the question is about"
    return None


def _population_column_names_people(
    r: Requirement, listed: dict[str, list[str]], outcomes: set[str]
) -> str | None:
    """A number or an identifier has no level that says who a row is: as a population it names no
    rows, and the column is then lost to the adjustment."""
    if r.kind != "population":
        return None
    if bare := [c for c in r.columns if c in listed and not listed[c]]:
        return (
            f"{r.label}: {', '.join(bare)} lists no levels, so it cannot say who the question is "
            "about: name a column whose levels do, mark the population a gap with no column, or "
            "write no population requirement when every row of the table is one of them"
        )
    return None


def _levels_on_card(r: Requirement, listed: dict[str, list[str]], outcomes: set[str]) -> str | None:
    if r.levels and len(r.columns) == 1 and not listed.get(r.columns[0]):
        return f"{r.label}: {r.columns[0]} lists no levels on the data card, so none can be named"
    return None


def _levels_as_listed(
    r: Requirement, listed: dict[str, list[str]], outcomes: set[str]
) -> str | None:
    real = (listed.get(r.columns[0]) or []) if len(r.columns) == 1 else []
    if r.levels and real and (absent := [v for v in r.levels if v not in real]):
        return (
            f"{r.label}: {r.columns[0]} does not hold {', '.join(absent)}; its levels are: "
            f"{', '.join(real)}"
        )
    return None


def _exact_exposure_places_all(
    r: Requirement, listed: dict[str, list[str]], outcomes: set[str]
) -> str | None:
    real = (listed.get(r.columns[0]) or []) if len(r.columns) == 1 else []
    if not (r.levels and real) or [v for v in r.levels if v not in real]:
        return None
    if (
        r.kind in ("exposure", "outcome")
        and r.coverage == "exact"
        and (unplaced := _unplaced(r, real))
    ):
        return (
            f"{r.label}: {r.columns[0]} also holds {', '.join(unplaced)}, which the question does "
            "not name, so the column is not an exact cover: mark it derived, which records the "
            "levels nobody has placed as a plan requirement"
        )
    return None


def _over_requirements(problem: Callable[..., str | None]) -> Callable[[_Map], str | None]:
    """The check of a rule that each requirement may break: the first problem found."""

    def check(call: _Map) -> str | None:
        listed, outcomes = call.listed, call.outcomes
        return call.first(lambda r: problem(r, listed, outcomes))

    return check


MAP_RULES = (
    ToolRule("Requirement labels are distinct.", _distinct, "give each requirement its own label"),
    ToolRule(
        "A column defines the population once.",
        _defines_once,
        "give the levels of the population to one requirement",
    ),
    ToolRule("A gap has no column.", _gap_has_no_column, "leave the columns out of a gap"),
    ToolRule(
        "A population without levels needs a column that lists a label from the question.",
        _population_names_rows,
        "mark the population a gap, or write none when every row is one of them",
    ),
    ToolRule(
        "A requirement that is not a gap names the columns that cover it.",
        _cover_named,
        "name the columns, or mark the requirement a gap",
    ),
    ToolRule(
        "Every column named is a column of the dictionary.",
        _columns_known,
        "name columns of the dictionary",
    ),
    ToolRule(
        "An exposure or an outcome is a column the recipe does not cut.",
        _question_columns_whole,
        "take the cut back with write_recipe_step withdraw, or name another column",
    ),
    ToolRule(
        "A covariate names no levels.",
        _over_requirements(_levels_where_allowed),
        "leave the levels out of this requirement",
    ),
    ToolRule(
        "An exact or derived population says who it is, with the levels of its column.",
        _over_requirements(_population_says_who),
        "give the levels, or mark the population a proxy or a gap",
    ),
    ToolRule(
        "Levels belong to one column.",
        _over_requirements(_levels_of_one_column),
        "name one column for the requirement",
    ),
    ToolRule(
        "The outcome cannot say who the question is about.",
        _over_requirements(_outcome_not_population),
        "define the population by another column",
    ),
    ToolRule(
        "A population column lists levels on the data card.",
        _over_requirements(_population_column_names_people),
        "name a column with levels, mark the population a gap, or write none",
    ),
    ToolRule(
        "A column whose levels are named lists levels on the data card.",
        _over_requirements(_levels_on_card),
        "name a column that lists its levels",
    ),
    ToolRule(
        "A level is a label the data card lists, spelled as it lists it.",
        _over_requirements(_levels_as_listed),
        "use the levels named in the refusal, spelled as listed",
    ),
    ToolRule(
        "A population does not name every level its column holds in the cleaned table.",
        _over_requirements(_population_restricts_rows),
        "write no population requirement when every row of the table is one of them",
    ),
    ToolRule(
        "An exposure or an outcome that is an exact cover places every level of its column: a "
        "column that also holds levels the question does not name is derived.",
        _over_requirements(_exact_exposure_places_all),
        "mark the coverage derived, which records the levels nobody has placed as a plan "
        "requirement",
    ),
)


def _map_refusal(ws: Any, args: MapArgs) -> str | None:
    """Why a map cannot be stored: the first rule it breaks."""
    found = violations(MAP_RULES, _Map(ws, args))
    return found[0][1] if found else None


def _precheck_map(raw: Any) -> str | None:
    """The rules of the map, asked before the researcher is: a map code would refuse once it is
    approved is never put to them, so an approval is never thrown away."""
    args = raw if isinstance(raw, MapArgs) else MapArgs.model_validate(raw)
    return _map_refusal(current_workspace(), args)


def _requirement_parts(ws: Any, r: Requirement) -> dict[str, Any]:
    """One requirement of a proposed map as the researcher reviews it: the levels of its column
    the requirement leaves out are listed by code, from the cleaned card."""
    real = (_listed(ws).get(r.columns[0]) or []) if len(r.columns) == 1 else []
    left = _unplaced(r, real) if r.levels and r.kind in ("exposure", "outcome") else []
    return {
        "label": r.label,
        "kind": r.kind,
        "columns": list(r.columns),
        "coverage": r.coverage,
        "levels": list(r.levels),
        "left_out": left,
        "note": r.note,
    }


def _map_data(raw: Any) -> dict[str, Any] | None:
    """The proposed map as data beside the words of the question that approves it."""
    args = raw if isinstance(raw, MapArgs) else MapArgs.model_validate(raw)
    ws = current_workspace()
    return {
        "kind": "question_map",
        "question": args.question,
        "input_kind": args.input_kind,
        "reason": args.reason,
        "requirements": [_requirement_parts(ws, r) for r in args.requirements],
    }


def _describe_map(args: MapArgs) -> str:
    """The proposed map in plain lines: the question, then one line per requirement with its
    columns, coverage and levels, so the researcher approves what they can read."""
    ws = current_workspace()
    lines = [f"Question: {args.question}"]
    for r in args.requirements:
        parts = _requirement_parts(ws, r)
        where = ", ".join(r.columns) if r.columns else "no column"
        line = f"- {r.kind}: {r.label} = {where} ({r.coverage})"
        if r.levels:
            line += f"; levels {', '.join(r.levels)}"
        if parts["left_out"]:
            line += f"; left for the plan: {', '.join(parts['left_out'])}"
        lines.append(line)
    if args.reason.strip():
        lines.append(f"Why this reading: {args.reason.strip()}")
    return "\n".join(lines)


def _map_schema(ws: Workspace) -> dict[str, Any]:
    schema = copy.deepcopy(MapArgs.model_json_schema())
    columns = [r["column"] for r in dictionary_of(ws)]
    enum_of(schema["$defs"]["Requirement"]["properties"]["columns"]["items"], columns)
    return schema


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
    with under_answer(answer.get("answer_ref", "")):
        put(
            ws,
            "question_map",
            kept,
            Actor.user if by == "researcher" else Actor.code,
            **_theirs(answer),
        )


def _theirs(record: dict[str, Any]) -> dict[str, Any]:
    """The answer a write of the researcher's population answer rests on: the gate it was at."""
    ref = record.get("answer_ref")
    return {"answer_ref": ref} if record.get("by") == "researcher" and ref else {}


def record_population(ctx: RunContext, ws: Any, answer: dict[str, Any]) -> None:
    """Store the answer to who the question is about and put it in the map, with the roles and the
    split that follow from the map. Before a map exists the answer is only stored: the map takes it
    when it is stored (``set_population``)."""
    with under_answer(answer.get("answer_ref", "")):
        _record_population(ctx, ws, answer)


def _record_population(ctx: RunContext, ws: Any, answer: dict[str, Any]) -> None:
    if not question_rows(ws):
        put(
            ws,
            population.ANSWER,
            answer,
            Actor.user if answer["by"] == "researcher" else Actor.code,
            **_theirs(answer),
        )
        return
    given_before = _roles_of_map(
        [(r["kind"], r["column"]) for r in question_rows(ws) if r.get("column")]
    )
    put(
        ws,
        population.ANSWER,
        answer,
        Actor.user if answer["by"] == "researcher" else Actor.code,
        **_theirs(answer),
    )
    set_population(ws)
    roles = _roles_of_map([(r["kind"], r["column"]) for r in question_rows(ws) if r.get("column")])
    _set_map_roles(ws, roles, given_before)
    derived.refresh_split_and_findings(ctx, ws, defer=True)


def kept_covariates(ws: Any, mapped: list[dict[str, Any]], question: str) -> list[dict[str, Any]]:
    """The covariate rows a new map keeps when it names none of its own: those of the map it
    replaces, else those the agent chose in an earlier run (``carried_covariates``). A repair of
    the meaning of a column or of the population must not drop the covariates the map had. A
    column the dictionary no longer holds is not kept."""
    if any(r["kind"] == "covariate" for r in mapped):
        return []
    columns = {r["column"] for r in dictionary_of(ws)} if ws.get("dictionary") else None
    earlier = [r for r in question_rows(ws) if r["kind"] == "covariate" and r.get("column")]
    if not earlier:
        earlier = [
            {
                "requirement": r.subject.removeprefix("covariate:"),
                "kind": "covariate",
                "column": r.value["column"],
                "coverage": r.value.get("coverage") or "exact",
                "note": r.reason,
            }
            for r in ledger.carried_covariates(ws, mapped)
            if r.value.get("column")
        ]
    return [
        {**r, "question": question, "coverage_by": r.get("coverage_by") or "agent"}
        for r in earlier
        if columns is None or r["column"] in columns
    ]


def _map_question(ctx: RunContext, raw: Any) -> dict[str, Any]:
    args = raw if isinstance(raw, MapArgs) else MapArgs.model_validate(raw)
    ws = current_workspace()
    if found := violations(MAP_RULES, _Map(ws, args)):
        return observation(found)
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
    rows += kept_covariates(ws, rows, args.question.strip())
    put(ws, "question_map", rows)
    reading = QuestionReading(
        question=args.question.strip(), input_kind=args.input_kind, reason=args.reason.strip()
    )
    put(ws, "question_reading", reading.model_dump(mode="json"), Actor.agent)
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
    return accepted(
        rows=len(rows),
        split=split.get("kind"),
        split_reason=split.get("reason"),
        **({"population": population} if population else {}),
        **_mapping_guidance(ws, rows),
    )


#: Exposure columns from which the result of a mapping says what the number costs the literature
#: stage; the agent decides, there is no cap.
MANY_EXPOSURES = 5

_COMPARATIVE = (
    "In a comparative question (beyond, add to, compared with, so với), the block compared "
    "against is the covariate or baseline, not the exposure; check that the map says so."
)


def _mapping_guidance(ws: Workspace, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Advice the agent reads after a mapping, only when the run gives it a goal; the choice and
    its reason stay the agent's."""
    if not limits_of(ws).outcome_tasks:
        return {}
    exposures = {r["column"] for r in rows if r.get("kind") == "exposure" and r.get("column")}
    found = {"guidance": _COMPARATIVE}
    if len(exposures) >= MANY_EXPOSURES:
        found["observation"] = (
            f"{len(exposures)} exposures make {len(exposures)} literature cells; keep them if the "
            "question needs each, and say why in your note"
        )
    return found


# -- define_outcome ----------------------------------------------------------------------------


class OutcomeAlt(BaseModel):
    column: str = Field(description="Another column of the dictionary the student could take.")
    does: str = Field(
        description="One line: what the study explains if the student takes this column instead. "
        "State no number of your own."
    )


class OutcomeArgs(BaseModel):
    question_id: str | None = Field(
        None,
        description="Legacy argument. Leave empty; this tool does not choose the question.",
    )
    column: str = Field(description="The outcome column of the dictionary.")
    alternatives: list[OutcomeAlt] = Field(
        default_factory=list,
        description="Up to two other columns that could reasonably be this study's outcome, each "
        "with what it would mean; the student sees them as the choices beside your pick. Code "
        "drops one that is not a valid outcome here. Leave it empty when your pick is the only "
        "reasonable one.",
    )


_LEAKAGE_NOT_JUDGED = (
    "leakage flags are not judged yet: they read the exploration rows only, and no split leaves "
    "such rows"
)


_OUTCOME_SUMMARY = (
    "Define the working outcome column. The researcher approves it. Code flags columns that "
    "predict the outcome almost perfectly, "
    "without any effect size."
)
_OUTCOME_EXAMPLE = 'define_outcome(question_id="q1", column="ConvertedCompYearly")'


@dataclass(frozen=True)
class _Outcome:
    ws: Workspace
    column: Any
    question_id: Any


def _outcome_known(call: _Outcome) -> str | None:
    if unknown_columns(call.ws, [call.column]):
        return f"{call.column} is not in the dictionary"
    return None


def _outcome_whole(call: _Outcome) -> str | None:
    if call.column in cut_columns(call.ws):
        return already_cut([call.column])
    return None


def _question_chosen(call: _Outcome) -> str | None:
    if not is_exploring(call.ws) and call.question_id is not None:
        return "leave question_id empty when defining an outcome column"
    return None


def _in_map(call: _Outcome) -> str | None:
    rows = question_rows(call.ws)
    if (
        not is_exploring(call.ws)
        and rows
        and call.column not in {r["column"] for r in rows if r["kind"] == "outcome"}
    ):
        return f"{call.column} is not an outcome column of the question map; map the question first"
    return None


OUTCOME_RULES = (
    ToolRule(
        "The column is a column of the dictionary.",
        _outcome_known,
        "name a column of the dictionary",
    ),
    ToolRule(
        "The column is one the recipe does not cut.",
        _outcome_whole,
        "take the cut back with write_recipe_step withdraw, or name another column",
    ),
    ToolRule(
        "Leave question_id empty. In an open run, a legacy question_id has no effect.",
        _question_chosen,
        "leave question_id empty",
    ),
    ToolRule(
        "Once the question is mapped, the column is an outcome column of the question map.",
        _in_map,
        "map the question first, or name its outcome column",
    ),
)


def _valid_alternatives(ws: Workspace, args: dict[str, Any]) -> list[tuple[str, str]]:
    """``(column, does)`` of the alternatives the agent proposed that pass the rules of an outcome
    here, at most ``ALTERNATIVES_MAX``; when none does, the other outcome columns of the question
    map, in words code wrote."""
    pick = args.get("column")
    variables = (ws.get("data_card") or {}).get("variables") or []
    found: list[tuple[str, str]] = []
    for alt in args.get("alternatives") or []:
        column = alt.get("column") if isinstance(alt, dict) else getattr(alt, "column", None)
        says = alt.get("does") if isinstance(alt, dict) else getattr(alt, "does", "")
        if column == pick or any(column == c for c, _ in found):
            continue
        call = _Outcome(ws, column, args.get("question_id"))
        if violations(OUTCOME_RULES, call):
            continue
        card = [str(v) for v in variables if v.get("name") == column]
        if (line := plain_words(str(says or ""), [*card, str(pick)])) is not None:
            found.append((column, line))
    if not found:
        mapped = [r["column"] for r in question_rows(ws) if r["kind"] == "outcome"]
        for column in dict.fromkeys(c for c in mapped if c and c != pick):
            if not violations(OUTCOME_RULES, _Outcome(ws, column, args.get("question_id"))):
                found.append((column, f"The study explains {column} instead of {pick}."))
    return found[:ALTERNATIVES_MAX]


def _outcome_options(args: Any) -> list[AskOption] | None:
    """The pick of the agent first and recommended, then the alternatives that passed; ``None``
    when none did, so the gate keeps approve and reject."""
    plain = args.model_dump() if isinstance(args, OutcomeArgs) else dict(args)
    found = _valid_alternatives(current_workspace(), plain)
    if not found:
        return None
    column = str(plain["column"])
    return options_of(
        column,
        f"Fixes {column} as the outcome with the exposure shown; code then flags the columns that "
        "predict it almost perfectly.",
        [(c, c, says) for c, says in found],
    )


def _outcome_taken(args: Any, chosen: str) -> dict[str, Any] | None:
    """The call of the alternative the researcher picked: the same question with its column."""
    plain = args.model_dump() if isinstance(args, OutcomeArgs) else dict(args)
    column = chosen_key(chosen)
    valid = {c for c, _ in _valid_alternatives(current_workspace(), plain)}
    if column is None or column not in valid:
        return None
    return {**plain, "column": column, "alternatives": []}


def outcome_refusal(ws: Any, args: dict[str, Any]) -> str | None:
    """Why an outcome cannot be defined; the tool's precheck asks it before the researcher is
    asked."""
    found = violations(OUTCOME_RULES, _Outcome(ws, args.get("column"), args.get("question_id")))
    return found[0][1] if found else None


def _precheck_outcome(raw: Any) -> str | None:
    plain = raw.model_dump() if isinstance(raw, BaseModel) else dict(raw)
    return outcome_refusal(current_workspace(), plain)


def _outcome_schema(ws: Workspace) -> dict[str, Any]:
    schema = copy.deepcopy(OutcomeArgs.model_json_schema())
    cut = cut_columns(ws)
    columns = [r["column"] for r in dictionary_of(ws) if r["column"] not in cut]
    if not is_exploring(ws) and (
        mapped := {r["column"] for r in question_rows(ws) if r["kind"] == "outcome"}
    ):
        columns = [c for c in columns if c in mapped]
    enum_of(schema["properties"]["column"], columns)
    return schema


#: Who stands behind the outcome now in force: the researcher approved it, the agent chose it and
#: the researcher has not answered yet, or the agent chose it and nothing asked the researcher.
OUTCOME_APPROVED = "approved"
OUTCOME_AWAITING = "awaiting_researcher"
OUTCOME_AGENT = "agent"
OUTCOME_REJECTED = "rejected"


def _record_working_outcome(ctx: RunContext, raw: Any) -> dict[str, Any] | None:
    """The agent's part of ``define_outcome`` in an open case when the researcher is away: its
    pick is recorded as the working outcome, awaiting the researcher, with the leakage flags code
    computes from the exploration rows. What is the researcher's (their confirmation of the map's
    row, of the exposure, the answer kept for the project) waits for their approval of the
    question, which stays in the inbox."""
    ws = current_workspace()
    if not is_exploring(ws):
        return None
    done = _define_outcome(ctx, raw, awaiting=True)
    if "error" in done:
        return {"working_outcome_not_recorded": done["error"]}
    return {
        "working_outcome": done["outcome"],
        "working_outcome_status": OUTCOME_AWAITING,
        "leakage_flags": done.get("leakage_flags"),
    }


def _outcome_rejected(ctx: RunContext, raw: Any) -> None:
    """The researcher did not approve the queued pick: the working outcome stays the agent's
    reading, marked as one they refused."""
    args = raw if isinstance(raw, OutcomeArgs) else OutcomeArgs.model_validate(raw)
    ws = current_workspace()
    held = ws.get("outcome") or {}
    if held.get("column") == args.column and held.get("status") == OUTCOME_AWAITING:
        put(ws, "outcome", {**held, "status": OUTCOME_REJECTED}, Actor.agent)


def _define_outcome(ctx: RunContext, raw: Any, *, awaiting: bool = False) -> dict[str, Any]:
    args = raw if isinstance(raw, OutcomeArgs) else OutcomeArgs.model_validate(raw)
    ws = current_workspace()
    if found := violations(OUTCOME_RULES, _Outcome(ws, args.column, args.question_id)):
        return observation(found)
    # as a model reads it: a concern is stored in the outcome and prints the counts the card shows
    card = DataCard.model_validate(card_shown(ws, ws.get("data_card")))
    concerns = card.concerns(args.column, as_outcome=True)
    # a key identifies rows and so predicts anything: it is not screened. A key is a column code
    # found to be an identifier or one the researcher confirmed, never a role a model typed.
    keys = key_columns(ws)
    screened = [r["column"] for r in dictionary_of(ws) if r["column"] not in keys]
    # a column is flagged from the exploration rows only, as the screening reads them; with no
    # split yet, or none that leaves exploration rows, nothing is read and the flags are not judged
    rows = screen.exploration_rows(ws)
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
    approved = answered_by() == "researcher"
    put(
        ws,
        "outcome",
        {
            "column": args.column,
            "question_id": None,
            "concerns": concerns,
            "status": OUTCOME_APPROVED
            if approved
            else OUTCOME_AWAITING
            if awaiting
            else OUTCOME_AGENT,
        },
        Actor.agent,
    )
    # the approval of the researcher makes the column's role theirs, as it makes the outcome theirs
    mark = "researcher" if approved else "model"
    dictionary = [
        {**r, "role": "outcome", "source_marks": {**r["source_marks"], "role": mark}}
        if r["column"] == args.column
        else r
        for r in dictionary_of(ws)
    ]
    if approved:
        put(ws, "dictionary", dictionary, Actor.user, answer_ref=answer_ref())
    else:
        put(ws, "dictionary", dictionary)
    if answered_by() == "researcher" and not is_exploring(ws):
        # approving this column as the outcome is the researcher's confirmation of the map's row
        # for it, so no later question asks the same thing again
        mapped = question_rows(ws)
        ours = [r["kind"] == "outcome" and r.get("column") == args.column for r in mapped]
        if any(ours):
            owned = [
                {**r, "coverage_by": "researcher"} if mine else r
                for r, mine in zip(mapped, ours, strict=True)
            ]
            put(ws, "question_map", owned, Actor.user, answer_ref=answer_ref())
        # the gate showed the exposure with the outcome, so the same approval confirms it
        own_roles(ws, ("exposure",), answer_ref=answer_ref())
    flags = found["flags"]
    put(ws, "leakage", {"outcome": args.column, "flags": flags, "judged": judged}, Actor.code)
    derived.refresh_cross_rules(ctx, ws)  # the outcome is read only through its empty cells
    derived.refresh_split_and_findings(ctx, ws, defer=True)
    reading = (ws.get("question_reading") or {}).get("question")
    objective = str((ws.get("intent") or {}).get("objective") or "").strip()
    question = reading or objective
    if question and answered_by() == "researcher":
        # the project keeps the outcome the researcher approved for their own question, so a
        # later run on this file proposes it as theirs instead of asking from nothing
        keep_answer(ctx, OUTCOME_TOPIC, OUTCOME_TOPIC, args.column, question)
    answer = accepted(outcome=args.column, concerns=concerns)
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
    parts = ["Working outcome for the exploration."] if is_exploring(ws) else []
    if earlier := earlier_outcome_of(ws):
        said = (
            f"You approved {earlier['column']} as the outcome of this same question on this "
            f"file {earlier['where']}"
        )
        parts.append(
            f"{said}; approving keeps your answer."
            if earlier["column"] == args.column
            else f"{said}; this proposes {args.column} instead."
        )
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
    shown = " ".join(parts)
    if not is_exploring(ws) and (exposure := _exposure_shown(ws)):
        # The exposure is a line of its own: a long prompt is cut at a line, so the outcome is
        # never lost with it, and the exposure the approval fixes is shown whole or not at all.
        shown += (
            f"\n{exposure} Approving confirms both the outcome and the exposure; type a line to "
            "change either one."
        )
    return shown


#: The columns of a block exposure the outcome question names; the rest are in the stage's report,
#: so the question stays short enough to be shown whole.
SHOWN_COLUMNS = 4


def _exposure_shown(ws: Workspace) -> str:
    """The exposure of the question map with what its column is said to mean, or nothing when no
    column covers it: the gate that fixes the outcome fixes the pair. A question with several
    exposures (what is known at enrolment, what the first semester adds) names each of them."""
    rows = [r for r in question_rows(ws) if role_row(r) and r["kind"] == "exposure"]
    if not rows or not rows[0].get("column"):
        return ""
    blocks: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        if r.get("column"):
            blocks.setdefault(str(r.get("requirement") or r["column"]), []).append(r)
    if len(blocks) == 1 and len(next(iter(blocks.values()))) == 1:
        row = rows[0]
        named = next((r for r in dictionary_of(ws) if r["column"] == row["column"]), {})
        meaning = str(named.get("meaning") or "").strip()
        # the requirement is the researcher's own words for it; a model's reading of the column
        # can drop what their question says (paid classes read as classes)
        said = str(row.get("requirement") or "").strip()
        head = (
            f"The exposure is {said} (column {row['column']}, {row['coverage']})"
            if said
            else f"The exposure is {row['column']} ({row['coverage']})"
        )
        return head + (f": {meaning}." if meaning else ".")
    # A requirement the data meet with several columns is named with how many and its first
    # ones: the approval fixes the whole block, not its first column.
    parts = []
    for said, held in blocks.items():
        columns = [r["column"] for r in held]
        if len(columns) == 1:
            parts.append(f"{said} (column {columns[0]}, {held[0]['coverage']})")
            continue
        named = ", ".join(columns[:SHOWN_COLUMNS])
        if len(columns) > SHOWN_COLUMNS:
            named += f" and {len(columns) - SHOWN_COLUMNS} more, each in the report of this stage"
        parts.append(f"{said} ({len(columns)} columns: {named}; {held[0]['coverage']})")
    lead = "The exposure is" if len(parts) == 1 else "The exposures are"
    return f"{lead} {'; and '.join(parts)}."


def question_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "propose_questions",
                describe(_PROPOSE_SUMMARY, PROPOSE_RULES, [_PROPOSE_EXAMPLE]),
                ProposeArgs,
                _propose_questions,
                mutates=True,
            ),
            PROPOSE_QUESTIONS.name,
            schema=_propose_schema,
        ),
        HarnessTool(
            Tool(
                "map_question",
                describe(_MAP_SUMMARY, MAP_RULES, [_MAP_EXAMPLE]),
                MapArgs,
                _map_question,
                mutates=True,
            ),
            MAP_QUESTION.name,
            defers=True,
            schema=_map_schema,
            precheck=_precheck_map,
            describe=on(MapArgs, _describe_map),
            data=on(MapArgs, _map_data),
            # the researcher approves the whole map: no requirement is cut from the question
            preserve_prompt=True,
        ),
        HarnessTool(
            Tool(
                "define_outcome",
                describe(_OUTCOME_SUMMARY, OUTCOME_RULES, [_OUTCOME_EXAMPLE]),
                OutcomeArgs,
                _define_outcome,
                mutates=True,
            ),
            DEFINE_OUTCOME,
            describe=on(OutcomeArgs, _describe_outcome),
            options=_outcome_options,
            take=_outcome_taken,
            defers=True,
            schema=_outcome_schema,
            precheck=_precheck_outcome,
            when_queued=_record_working_outcome,
            when_refused=_outcome_rejected,
        ),
    ]
