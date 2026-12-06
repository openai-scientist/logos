"""describe: the Engineer looks at the exploration rows of a hypothesis's program through the
output firewall, without writing code: counts and means by group (a binned exposure-outcome table
when the groups are the exposure's), or the estimate of the program inside one level of a column.

The rows are the ones the tree reads (``tree.state(ws)['rows']``), so a confirmation row is never
in a look, and the tool is offered in an explore round only. A table is ``logos_tables``'
``table_one`` through ``screened_call``: a group or a level under ``min_cell`` rows is left out and
an answer that breaks a rule of the firewall is withheld. A level's estimate is the registry's, on
the program's own rows narrowed to that level; it is read as a description and has no p-value, so
the tree's adjusted p does not count it, and the tree states that once."""

from __future__ import annotations

import math
import re
from typing import Any, Literal

from logos_analysis.diagnose_op import on_analysis
from logos_analysis.program import prepare
from logos_contract.artifacts import IndexedExperiment, RowFilter
from logos_engine import Tool
from logos_engine.context import RunContext
from logos_engine.harness import Workspace
from logos_tables.firewall import WITHHELD, screen_answer, screened_call
from pydantic import BaseModel, Field
from scipy import stats

from logos_execution import explore, tree
from logos_execution.data.results import FORK, program_result
from logos_execution.data.subgroups import unit_column
from logos_execution.data.tables import part_rows
from logos_execution.tools.common import refuse
from logos_execution.workspace import (
    DataUnavailable,
    card_for,
    held,
    hypothesis_of,
    limits_of,
    plan_of,
)

#: What the tree states once when a level's estimate was read: it has no test, so no adjusted p.
LEVEL_LIMIT = (
    "estimates read inside one level of a column (describe) are descriptions of the exploration "
    "rows: they carry no p-value and the adjusted p of the tree does not count them"
)


class DescribeArgs(BaseModel):
    hypothesis_id: str = Field(description="A hypothesis of the plan; its main program's rows.")
    view: Literal["groups", "level", "strata"] = Field(
        "groups",
        description="groups: the rows, and the mean and spread (or the share of each level) of "
        "columns, in each group of by. level: the program's estimate on the rows inside one "
        "level of by. strata: the program's estimate inside each level of by (up to six levels) "
        "and the difference of each level from the first, with its interval.",
    )
    by: str | None = Field(
        None,
        description="The column that makes the groups, or the column whose level is read. Leave "
        "it out for the program's exposure: a number with more than two values is cut into "
        "tertiles, which gives a binned exposure-outcome table.",
    )
    columns: list[str] = Field(
        default_factory=list,
        description="groups only: the columns described in each group. Leave it out for the "
        "program's outcome.",
    )
    level: str | None = Field(
        None, description="level only: the level of by whose rows the estimate is read on."
    )


def _prepared(
    ctx: RunContext, ws: Workspace, program: IndexedExperiment, hid: str, extra: list[str]
) -> tuple[Any, Any] | str:
    """The program's analysed exploration rows with the columns ``extra`` also read, and the
    table's frame and the rows kept; or the reason they cannot be had."""
    found = held(ctx, ws)
    keep = part_rows(found.labels, tree.state(ws)["rows"]["part"])
    wide = program.model_copy(update={"covariates": [*program.covariates, *extra]})
    card = card_for(ctx, ws, hid, extra)
    analysis = prepare(
        wide,
        card,
        found.primary,
        explore._seed(f"describe:{hid}"),
        keep,
        unit_column(found.primary),
    )
    if isinstance(analysis, str):
        return f"the program's rows cannot be read ({analysis})"
    return analysis, (found, keep, card)


def _groups(analysis: Any, program: IndexedExperiment, args: DescribeArgs, by: str, min_cell: int):
    listed = args.columns or list(program.outcome)
    missing = [c for c in [by, *listed] if c not in analysis.frame.columns]
    if missing:
        return refuse(f"{', '.join(missing)} is not a column of the program's rows")
    answer = screened_call(
        analysis.frame[list(dict.fromkeys([by, *listed]))],
        "table_one",
        {"exposure": by, "covariates": listed, "min_cell": min_cell},
    )
    if answer == {"error": WITHHELD}:
        return refuse(WITHHELD)
    # Only the groups that passed the screen are counted: a total of every row would give the size
    # of a group that was left out.
    shown = sum(g["n"] for g in answer["table_one"]["groups"])
    return {"hypothesis_id": args.hypothesis_id, "rows_in_groups_shown": shown, **answer}


def _in_level(
    analysis: Any,
    program: IndexedExperiment,
    context: tuple[Any, Any, Any],
    by: str,
    level: str,
    min_cell: int,
) -> dict[str, Any]:
    """The program's estimate on the rows inside ``level`` of ``by``: ``estimate`` (value, interval,
    rows, and the standard error and degrees of freedom the family reports) or ``why`` it is not
    read."""
    inside = int((analysis.frame[by].astype(str) == level).sum())
    if inside < min_cell:
        return {"why": f"fewer than {min_cell} rows are in the level {level}", "rows": inside}
    found, keep, card = context
    narrowed = program.model_copy(
        update={
            "covariates": [c for c in program.covariates if c != by],
            "population": [*program.population, RowFilter(variable=by, levels=[level])],
        }
    )
    result = program_result(
        narrowed,
        card,
        found.primary,
        keep,
        explore._seed(f"describe:{by}:{level}"),
        0,
        kind=FORK,
    )
    estimate = result.get("estimate")
    if estimate is None:
        return {"rows": inside, "why": f"not computed ({result.get('not_computed')})"}
    # The fit's own support is what leaves, screened here: the count above came from another
    # frame, and the gap between the two would give the rows that fit dropped.
    if estimate.get("n_used", 0) < min_cell:
        return {"why": f"the estimate in the level {level} rests on fewer than {min_cell} rows"}
    return {
        "rows": inside,
        "estimate": {
            k: estimate.get(k) for k in ("value", "ci_low", "ci_high", "n_used", "se", "df")
        },
    }


def _state_level_limit(ws: Workspace) -> None:
    with ws.exclusive():
        state = tree.state(ws)
        if LEVEL_LIMIT not in state["limits"]:
            state["limits"].append(LEVEL_LIMIT)
            tree.save(ws, state)


def _level(
    ws: Workspace,
    analysis: Any,
    program: IndexedExperiment,
    context: tuple[Any, Any, Any],
    args: DescribeArgs,
    by: str,
    min_cell: int,
) -> dict[str, Any]:
    if args.level is None:
        return refuse("level needs the level of by to read")
    if by in (*program.exposure, *program.outcome):
        return refuse(f"{by} is the exposure or the outcome of the program; name another column")
    if by not in analysis.frame.columns:
        return refuse(f"{by} is not a column of the program's rows")
    found = _in_level(analysis, program, context, by, args.level, min_cell)
    if "estimate" not in found:
        if "rows" in found and "why" in found and found["why"].startswith("not computed"):
            return {
                "hypothesis_id": args.hypothesis_id,
                "rows_in_level": found["rows"],
                "estimate": None,
                "not_computed": found["why"],
            }
        return refuse(found["why"])
    _state_level_limit(ws)
    return {
        "hypothesis_id": args.hypothesis_id,
        "estimate": {k: found["estimate"][k] for k in ("value", "ci_low", "ci_high", "n_used")},
        "next": "a description of these rows with no p-value; analyze runs a test the tree counts",
    }


#: The most levels a strata view reads: each is one fit of the program.
MAX_STRATA = 6


def difference(first: dict[str, Any], other: dict[str, Any]) -> dict[str, Any] | None:
    """``other`` minus ``first``, two estimates fitted on separate rows, so independent: the
    difference of the values, its standard error the root of the sum of the squared standard
    errors, and its 95% interval from a Welch t (the degrees of freedom of both fits) or, when a
    fit reports no degrees of freedom, from the normal law. A fit with no standard error has it
    from the width of its 95% interval. None when a standard error is not positive."""

    def se_of(e: dict[str, Any]) -> float | None:
        if isinstance(e.get("se"), int | float) and e["se"] > 0:
            return float(e["se"])
        width = e["ci_high"] - e["ci_low"]
        return float(width / (2 * 1.959963984540054)) if width > 0 else None

    se1, se2 = se_of(first), se_of(other)
    if se1 is None or se2 is None:
        return None
    se = math.hypot(se1, se2)
    d1, d2 = first.get("df"), other.get("df")
    if isinstance(d1, int | float) and isinstance(d2, int | float):
        df = se**4 / (se1**4 / d1 + se2**4 / d2)
        quantile, basis = float(stats.t.ppf(0.975, df)), "welch_t"
    else:
        quantile, basis = 1.959963984540054, "normal"
    value = float(other["value"] - first["value"])
    return {
        "value": value,
        "ci_low": value - quantile * se,
        "ci_high": value + quantile * se,
        "se": se,
        "basis": basis,
    }


def _strata(
    ws: Workspace,
    analysis: Any,
    program: IndexedExperiment,
    context: tuple[Any, Any, Any],
    args: DescribeArgs,
    by: str,
    min_cell: int,
) -> dict[str, Any]:
    if by in (*program.exposure, *program.outcome):
        return refuse(f"{by} is the exposure or the outcome of the program; name another column")
    if by not in analysis.frame.columns:
        return refuse(f"{by} is not a column of the program's rows")
    cells = analysis.frame[by].astype(str)
    levels = sorted(str(v) for v in cells.unique())
    if len(levels) > MAX_STRATA:
        return refuse(f"{by} has {len(levels)} levels; a strata view reads {MAX_STRATA} at most")
    read = {level: _in_level(analysis, program, context, by, level, min_cell) for level in levels}
    shown = {
        level: (
            {"estimate": {k: found["estimate"][k] for k in _STRATUM_KEYS}, "rows": found["rows"]}
            if "estimate" in found
            else {"not_read": found["why"]}
        )
        for level, found in read.items()
    }
    computed = [level for level in levels if "estimate" in read[level]]
    # the level with the most rows is the reference; the bucket of merged rare levels never is
    singles = [level for level in computed if not _MERGED_LEVELS.match(level)]
    reference = max(singles or computed, key=lambda level: read[level]["rows"], default=None)
    differences = {}
    for level in (level for level in computed if level != reference):
        found = difference(read[reference]["estimate"], read[level]["estimate"])
        differences[level] = found if found is not None else {"not_read": "no standard error"}
    _state_level_limit(ws)
    return {
        "hypothesis_id": args.hypothesis_id,
        "by": by,
        "strata": shown,
        "reference_level": reference,
        "difference_from_reference": differences,
        "method": "each level is fitted on its own rows; a difference is of two independent "
        "estimates, not a test of an interaction term",
        "next": "a description of these rows with no p-value; analyze runs a test the tree counts",
    }


_STRATUM_KEYS = ("value", "ci_low", "ci_high", "n_used")
_MERGED_LEVELS = re.compile(r"^<\d+ levels below min_cell>$")


def describe_tool(ws: Workspace) -> Tool[Any]:
    def run(ctx: RunContext, args: DescribeArgs) -> dict[str, Any]:
        if not tree.explore_round(ws) or tree.ended(ws):
            return refuse("describe reads the exploration rows of an explore round")
        if not tree.state(ws)["rows"]:
            return refuse("the tree reads no rows: its limits say why")
        hypothesis = hypothesis_of(plan_of(ws), args.hypothesis_id)
        if hypothesis is None:
            return refuse(f"{args.hypothesis_id} is not a hypothesis of the plan")
        program = IndexedExperiment.model_validate(hypothesis["program"])
        by = args.by or (program.exposure[0] if program.exposure else None)
        if by is None:
            return refuse("the program has no exposure: name the column in by")
        own = {*program.exposure, *program.outcome, *program.covariates}
        extra = [c for c in dict.fromkeys([by, *args.columns]) if c not in own]
        try:
            prepared = _prepared(ctx, ws, program, args.hypothesis_id, extra)
        except DataUnavailable as error:
            return refuse(str(error))
        if isinstance(prepared, str):
            return refuse(prepared)
        analysis, context = prepared
        min_cell = limits_of(ws).min_cell
        if args.view == "groups":
            return _groups(analysis, program, args, by, min_cell)
        if args.view == "strata":
            return _strata(ws, analysis, program, context, args, by, min_cell)
        return _level(ws, analysis, program, context, args, by, min_cell)

    return Tool(
        "describe",
        "Look at the exploration rows of a hypothesis's program without writing code: the rows "
        "and the mean and spread of columns in each group of a column (view groups; by the "
        "exposure and the outcome it is a binned exposure-outcome table), or the program's "
        "estimate inside one level of a column (view level), or inside each level with the "
        "difference between levels and its interval (view strata). Only the exploration rows are "
        "read, a group or level under the minimum cell size is left out, and a look is a "
        "description: it has no p-value and decides nothing.",
        DescribeArgs,
        run,
        memo=False,
        mutates=True,
    )


class DiagnoseArgs(BaseModel):
    hypothesis_id: str = Field(description="A hypothesis of the plan; its main program is read.")
    kind: Literal["leverage", "residuals", "influence", "spread", "form"] = Field(
        description="leverage: the hat values of the design. residuals: studentized residuals, "
        "their tails and normality. influence: Cook's distances and the estimate without the most "
        "influential rows. spread: Breusch-Pagan and the residual spread by fitted value and by "
        "level. form: Ramsey RESET and the mean residual by bin of the exposure (a curved form "
        "against the linear one). Linear and logistic programs; spread and form are linear only."
    )


def diagnose_tool(ws: Workspace) -> Tool[Any]:
    def run(ctx: RunContext, args: DiagnoseArgs) -> dict[str, Any]:
        if not tree.explore_round(ws) or tree.ended(ws):
            return refuse("diagnose reads the exploration rows of an explore round")
        if not tree.state(ws)["rows"]:
            return refuse("the tree reads no rows: its limits say why")
        hypothesis = hypothesis_of(plan_of(ws), args.hypothesis_id)
        if hypothesis is None:
            return refuse(f"{args.hypothesis_id} is not a hypothesis of the plan")
        program = IndexedExperiment.model_validate(hypothesis["program"])
        try:
            prepared = _prepared(ctx, ws, program, args.hypothesis_id, [])
        except DataUnavailable as error:
            return refuse(str(error))
        if isinstance(prepared, str):
            return refuse(prepared)
        analysis, _ = prepared
        min_cell = limits_of(ws).min_cell
        answer = screen_answer(
            analysis.frame,
            args.kind,
            {"min_cell": min_cell},
            on_analysis(args.kind, analysis, min_cell),
        )
        if answer == {"error": WITHHELD}:
            return refuse(WITHHELD)
        return {
            "hypothesis_id": args.hypothesis_id,
            "program": program.experiment_id,
            **answer,
            "next": "a reading of the fit on the exploration rows; it is no test the tree counts",
        }

    return Tool(
        "diagnose",
        "Read how the regression of a hypothesis's main program fits the exploration rows: the "
        "leverage of the design, the studentized residuals, the influence of single rows on the "
        "estimate, the spread of the residuals, or the functional form (a curved form against "
        "the linear one). Counts, quantiles and named conventions only, never a row; a signed "
        "value is a size and a sign. It decides nothing and is no test the tree counts.",
        DiagnoseArgs,
        run,
        memo=False,
        mutates=True,
    )
