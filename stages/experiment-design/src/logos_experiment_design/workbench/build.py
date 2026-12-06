"""Code builds the design of every hypothesis and a first answer on the exploration rows.

For each hypothesis, in this order: the contrast of the exposure, the estimand, the protocol, the
causal diagram, the program, the decision rule when the researcher already gave a smallest effect
that matters, the light diagnosis (the twin and the golden output of the program) and the first
answer. A part that cannot be made leaves a named gap and never stops the build of the others; the
checks of ``check`` say whether what was made is valid. Every sentence is written from facts the
code holds. Nothing here asks the researcher or reads a data row."""

from __future__ import annotations

import re
from typing import Any

from logos_analysis import rival_contrast, twin
from logos_analysis.finding import DIAGRAM_GAPS
from logos_analysis.program import golden, outcome_sources
from logos_contract.artifacts import IndexedExperiment
from logos_contract.artifacts.dataset import NUMERIC_MEASURES
from logos_contract.handoff_decisions import ROWS_KEPT
from logos_contract.words import PLAIN_WORDS
from logos_engine import StepError
from logos_engine.context import RunContext
from logos_engine.harness import Actor, Workspace
from logos_engine.i18n import add_words
from logos_engine.narrate import narrate

from logos_experiment_design import (
    adjustment,
    collinearity,
    covariates,
    derived,
    families,
    ledger,
    lines_words,
    premises,
    programs,
    releases,
    timing,
)
from logos_experiment_design.plan import (
    PLAN_ID,  # noqa: F401  (the plan the design feeds)
    current_diagnosis,
    label_reason,
    main_program,
    on_common_rows,
    robustness_forks,
)
from logos_experiment_design.problem_words import say as say_problem
from logos_experiment_design.science.diagnosis import DiagnosisError
from logos_experiment_design.tools.dag import (
    NOT_PLACED,
    barred_reason,
    confounders_of,
    dag_issues,
)
from logos_experiment_design.tools.diagnosis import (
    PROGRESS,
    RELATIONS_TEXT,
    _diagnose_one,
    _needed,
    _release_all,
    _rows_to_draw,
    settle_label,
    twin_fidelity,
    twin_scope,
    twin_size,
)
from logos_experiment_design.tools.estimands import (
    NO_EVENT,
    PER_UNIT,
    estimand_problems,
)
from logos_experiment_design.tools.program import constant_covariate_problems
from logos_experiment_design.tools.protocol import protocol_problems
from logos_experiment_design.workbench import choices, outlook, state
from logos_experiment_design.workbench import families as wb_families
from logos_experiment_design.workbench.gap_words import say
from logos_experiment_design.workspace import (
    DIRECTIONS,
    diagnosis_alpha,
    hypotheses_of,
    hypothesis_of,
    limits_of,
    mapping,
    margin_said,
    population_choice,
    put,
    timeline_of,
    variables_of,
    word_labels,
)

#: Marks the answer and the diagnosis of the workbench: the diagnosis holds a twin and a golden
#: output and no power, because no smallest effect that matters was set before the lock.
LIGHT = "light"
#: The reason of the label of a design whose power at the stated effect is not measured yet.
NOT_MEASURED_YET = (
    "the power at the stated effect is not measured yet: code measures it for the design that is "
    "locked, before the lock question (measure_power measures it now), and until then the result "
    "is labelled exploratory"
)
EXPLORATION = "exploration"


def _single(h: dict[str, Any]) -> tuple[str, str] | None:
    if len(h["exposure"]) == 1 and len(h["outcome"]) == 1:
        return h["exposure"][0], h["outcome"][0]
    return None


def ordered_form(ws: Workspace, exposure: str, family: str | None) -> bool:
    """Whether the exposure has an order and numbers for its levels and the family can read it
    per one step: the form of the exposure is then a choice between a trend over every level and
    a contrast of two levels."""
    return programs.ordered_numbers(ws, exposure) and families.takes_number(family)


def _contrast(
    ctx: RunContext, ws: Workspace, hid: str, exposure: str, family: str | None = None
) -> list[str] | str | None:
    """``per unit`` for a numeric scale exposure. For groups, ``[reference, compared]``: the order
    the researcher gave in ask_comparison, else the one the agent set with set_comparison, else the
    two largest groups, largest first, with a gap that says nobody chose the order. An ordered
    exposure of numbers that ``family`` can read per step (``ordered_form``) takes ``per unit``
    from the researcher or the agent too, and by default: a trend over every level reads every
    row and answers "more of it" as asked, where a pair of levels sets the other rows aside.
    ``None`` when the groups cannot be released or fewer than two exist."""
    row = derived.known_of(ws).get(exposure) or {}
    if row.get("type") == "numeric" and row.get("measure") in NUMERIC_MEASURES:
        return PER_UNIT
    if releases.release_missing(ctx, ws, [releases.levels_args(ws, exposure)]):
        return None
    column = releases.shown_levels(ws, exposure) or {}
    levels = sorted(column.get("levels") or [], key=lambda x: (-x["count"], str(x["label"])))
    if len(levels) < 2:
        return None
    labels = {str(x["label"]) for x in levels}
    ordered = ordered_form(ws, exposure, family)
    said = ledger.comparison_reply(ws, hid)
    chosen = (ws.get(state.COMPARISON) or {}).get(hid) or {}
    for contrast in (said.get("contrast"), chosen.get("contrast")):
        if isinstance(contrast, list) and len(contrast) == 2 and set(contrast) <= labels:
            return [str(contrast[0]), str(contrast[1])]
        if ordered and contrast == PER_UNIT:
            return PER_UNIT
    if ordered:
        return PER_UNIT
    reference, compared = str(levels[0]["label"]), str(levels[1]["label"])
    state.add_gap(
        ws,
        "comparison_not_set",
        hid,
        say(
            "comparison_not_set",
            hid=hid,
            exposure=exposure,
            compared=compared,
            reference=reference,
        ),
    )
    return [reference, compared]


def rival_columns_awaiting_timing(ws: Workspace) -> dict[str, list[str]]:
    """The columns of the confounder rivals that stay out of the adjustment only because nobody
    said they came before the exposure, each with the hypotheses that name it. Only the
    researcher can place them, so the timing question lists each one."""
    known = variables_of(ws)
    found: dict[str, list[str]] = {}
    for h in hypotheses_of(ws):
        hid = h["id"]
        ends = [*(h.get("exposure") or []), *(h.get("outcome") or [])]
        outcome = (h.get("outcome") or [""])[0]
        for rival in (h.get("inquiry") or {}).get("rivals") or []:
            if rival.get("kind") != "confounder":
                continue
            for column in rival.get("columns") or []:
                if column not in known or column in ends:
                    continue
                if barred_reason(ws, hid, column, outcome, agent=False) != NOT_PLACED:
                    continue
                if hid not in found.setdefault(column, []):
                    found[column].append(hid)
    return found


def _rivals(ws: Workspace, h: dict[str, Any], exposure: str, outcome: str) -> list[str]:
    """The columns of the confounder rivals the hypothesis stage found, which code may adjust for;
    each rival that cannot be adjusted for is a named gap."""
    hid, known = h["id"], variables_of(ws)
    found: list[str] = []
    for index, rival in enumerate((h.get("inquiry") or {}).get("rivals") or []):
        field = f"{hid}.rival{index + 1}"
        columns = [c for c in rival.get("columns") or [] if c in known]
        if columns and rival.get("distinguishable"):
            # the hypothesis stage found the table can tell it apart: a design or a reason is due
            state.add_gap(
                ws,
                state.RIVAL_NOT_TESTED,
                field,
                say("rival_not_tested", hid=hid, statement=rival["statement"]),
            )
        if not columns:
            state.add_gap(
                ws,
                "rival_without_column",
                field,
                say("rival_without_column", hid=hid, statement=rival["statement"]),
            )
        elif rival["kind"] != "confounder":
            continue  # its limit is stated once the set is built (``_rival_limits``)
        else:
            for column in columns:
                why = (
                    barred_reason(ws, hid, column, outcome)
                    if column not in (exposure, outcome)
                    else "it is the exposure or the outcome"
                )
                if why:
                    state.add_gap(
                        ws,
                        "rival_column_barred",
                        f"{field}.{column}",
                        say(
                            "rival_column_barred",
                            hid=hid,
                            column=column,
                            statement=rival["statement"],
                            why=why,
                        ),
                    )
                else:
                    found.append(column)
    return list(dict.fromkeys(found))


def _rival_limits(ws: Workspace, h: dict[str, Any], adjusted: list[str]) -> None:
    """The limit each rival that is not a confounder leaves, stated from the set the program
    adjusts for: a column of the rival the set holds fixes part of that path; one it leaves out
    does not."""
    hid, known = h["id"], variables_of(ws)
    for index, rival in enumerate((h.get("inquiry") or {}).get("rivals") or []):
        columns = [c for c in rival.get("columns") or [] if c in known]
        if not columns or rival["kind"] == "confounder":
            continue
        inside = [c for c in columns if c in adjusted]
        state.add_gap(
            ws,
            "rival_not_adjusted",
            f"{hid}.rival{index + 1}",
            say(
                "rival_adjusted" if inside else "rival_not_adjusted",
                hid=hid,
                statement=rival["statement"],
                kind=str(rival["kind"]).replace("_", " "),
                columns=", ".join(inside or columns),
            ),
        )


def _common_cause_limits(ws: Workspace, h: dict[str, Any], adjusted: list[str]) -> None:
    """The limit each recorded common cause that the set leaves out leaves: the plan states it,
    with the reason it was left out, so it is never dropped silently. Code adds no column."""
    hid = h["id"]
    exposure, outcome = h["exposure"][0], h["outcome"][0]
    left = ledger.left_out_causes(ws, hid, adjusted)
    # a column the set holds now, or one no longer a common cause, is no limit any more
    for gap in state.stored_gaps(ws):
        mine = gap["kind"] == "common_cause_left_out" and gap["field"].startswith(f"{hid}.")
        if mine and gap["field"].removeprefix(f"{hid}.") not in left:
            state.drop_gaps(ws, gap["kind"], gap["field"])
    for column, reason in left.items():
        state.add_gap(
            ws,
            "common_cause_left_out",
            f"{hid}.{column}",
            say(
                "common_cause_left_out" if reason else "common_cause_left_out_unexplained",
                hid=hid,
                column=column,
                exposure=exposure,
                outcome=outcome,
                reason=reason,
            ),
        )


def _proposal_limits(ws: Workspace, h: dict[str, Any], refused: dict[str, str]) -> None:
    """The limit a proposed set leaves that the plan states, so no column is left out silently:
    each column the set proposed that code refused, with the reason."""
    hid = h["id"]
    for gap in state.stored_gaps(ws):
        if gap["kind"] == "proposed_column_refused" and gap["field"].startswith(f"{hid}."):
            state.drop_gaps(ws, "proposed_column_refused", gap["field"])
    for column, why in refused.items():
        state.add_gap(
            ws,
            "proposed_column_refused",
            f"{hid}.{column}",
            say("proposed_column_refused", hid=hid, column=column, why=why),
        )


def _population_order_limits(ws: Workspace, hid: str, row: dict[str, Any]) -> None:
    """The limit of rows chosen by a column the timeline places after the exposure: the exposure
    may have changed who is kept. The filter stays; the plan states it. Only a recorded order
    counts, never the name of a column."""
    # the columns of the hypothesis itself: the timeline does not place a derived exposure
    exposures = (hypothesis_of(ws, hid) or {}).get("exposure") or []
    own = {*exposures, *row.get("exposure", []), *row.get("outcome", [])}
    timeline = timeline_of(ws)
    for column in dict.fromkeys(f["variable"] for f in row.get("population") or []):
        before = [e for e in exposures if column not in own and timeline.precedes(e, column)]
        if before:
            state.add_gap(
                ws,
                "population_after_exposure",
                f"{hid}.{column}",
                say(
                    "population_after_exposure",
                    hid=hid,
                    column=column,
                    exposure=", ".join(before),
                ),
            )


def refresh_forecasts(ctx: RunContext, ws: Workspace, hid: str) -> None:
    """How well each rival test of ``hid`` tells its two worlds apart, forecast on the rows the
    plan carries for it now (``logos_analysis.rival_contrast``). A design that did not change keeps
    its forecast and costs nothing. A design with no answer on the exploration rows says that the
    forecast is not computed and why; nothing here blocks."""
    held = choices.fork_choices(ws, hid)
    changed = False
    for fork in robustness_forks(ws, hid):
        names = [
            n
            for n in (fork["name"], *fork.get("also", []))
            if ((held.get(n) or {}).get("rival") or {}).get("contrast")
        ]
        if not names:
            continue
        program = fork["program"]
        key = programs.sha(program.model_copy(update={"experiment_id": hid}))
        row = programs.versioned(program.model_dump(mode="json"))
        for name in names:
            chosen = held[name]
            contrast = chosen["rival"]["contrast"]
            if chosen.get("forecast_for") == key:
                continue
            asked = {k: v for k, v in contrast.items() if k != "discrimination"}
            found = {**asked, "discrimination": _discrimination(ctx, ws, hid, asked, row)}
            held[name] = {
                **chosen,
                "rival": {**chosen["rival"], "contrast": found},
                "forecast_for": key,
            }
            changed = True
    if changed:
        ws.put(state.FORKS, {**(ws.get(state.FORKS) or {}), hid: held}, Actor.code)
        choices.apply_robustness(ws, hid)


def _discrimination(
    ctx: RunContext, ws: Workspace, hid: str, contrast: dict[str, Any], row: dict[str, Any]
) -> dict[str, Any]:
    split = releases.rows_arg(ws)
    answer = explore_row(ctx, ws, hid, row, split) if split else None
    if not answer or "error" in answer:
        return {"not_computed": (answer or {}).get("error", "the table has no exploration rows")}
    if contrast["rows"] == "confirmation":
        found = outlook.projected(ws, answer)
        se = found["se"] if found else None
    else:
        width = answer["ci_high"] - answer["ci_low"]
        se = width / (2 * 1.959964) if width > 0 else None
    if se is None:
        return {"not_computed": "the answer has no interval"}
    return rival_contrast.discrimination(contrast, se)


def _population_words(h: dict[str, Any]) -> str:
    """The population the hypothesis stage stated; without one, the rows of the table."""
    stated = str((h.get("draft_estimand") or {}).get("population") or "").strip()
    return stated or "the rows of the table that the hypothesis is about"


def _estimand(
    ws: Workspace, h: dict[str, Any], option: dict[str, Any], contrast: Any
) -> dict[str, Any]:
    exposure, outcome = h["exposure"][0], h["outcome"][0]
    quote = str((h.get("draft_estimand") or {}).get("student_quote") or "").strip()
    return {
        "effect_measure": option["effect_measure"],
        "population": _population_words(h),
        # the researcher's own words, as the hypothesis stage kept them; never reworded here
        **({"question_quote": quote} if quote else {}),
        "exposure": {"variable": exposure, "contrast": contrast},
        "outcome": {"variable": outcome, "transform": None},
        "intercurrent": {
            "strategy": NO_EVENT,
            "note": "the table records no event after the exposure",
        },
        "summary_measure": _summary_words(ws, h["id"], option, outcome),
    }


def _summary_words(ws: Workspace, hid: str, option: dict[str, Any], outcome: str) -> str:
    """What the effect measure of ``hid`` means. For a family of an event it names the label that
    counts as the event and, when the outcome has more labels, the labels it is read against, so
    the estimand says the same as the program; otherwise the words of every family of the
    measure."""
    event = (ws.get(state.EVENTS) or {}).get(hid)
    if option["family"] not in state.NEEDS_EVENT or event is None:
        return families.measure_words(option["effect_measure"])
    words = f"the log odds ratio that {outcome} is {event}"
    others = against_of(ws, hid) or [
        x for x in (ws.get(state.EVENT_OPTIONS) or {}).get(hid) or [] if x != event
    ]
    if len(others) > 1:
        return f"{words}, against all its other labels together ({', '.join(others)})"
    return f"{words}, against {others[0]}" if others else words


def _protocol(h: dict[str, Any], contrast: Any, covs: list[str]) -> dict[str, str]:
    exposure, outcome = h["exposure"][0], h["outcome"][0]
    if h["claim_type"] == "causal":
        versus = (
            f"{contrast[1]} versus {contrast[0]}"
            if isinstance(contrast, list)
            else f"one more unit of {exposure}"
        )
        return {
            "eligibility": _population_words(h),
            "treatment_strategies": f"{exposure}: {versus}",
            "assignment": f"the observed {exposure}, adjusted for {', '.join(covs) or 'nothing'}",
            "time_zero": (
                f"the moment {exposure} is recorded; "
                f"the table does not show that it came before {outcome}"
            ),
            "follow_up": "none that the table shows",
            "outcome": outcome,
            "causal_contrast": f"{versus} on {outcome}",
            "assumptions": "no unmeasured confounding given the adjustment set",
        }
    return {
        "population": _population_words(h),
        "variables": f"{exposure} and {outcome}",
        "summary": "the difference or association between them",
    }


def against_of(ws: Workspace, hid: str) -> list[str]:
    """The labels the event of ``hid`` is compared with when the hypothesis compares it with some
    of the other labels only; empty: all the others together."""
    return list((ws.get(state.AGAINST) or {}).get(hid) or [])


def against_rest_column(outcome: str, event: str) -> str:
    """The name of the column a binarize transform writes: the named label of ``outcome`` as "1",
    every other label as "0"."""
    return f"{outcome} = {event}"


def _choice(
    option: dict[str, Any],
    exposure: str,
    outcome: str,
    contrast: Any,
    covs: list[str],
    event: str | None = None,
    per_step: dict[str, Any] | None = None,
    words: bool = False,
    rest: bool = False,
    against: list[str] | None = None,
) -> dict[str, Any]:
    """The choice of the program; ``per_step`` reads an ordered exposure as a number, ``words``
    says the outcome's levels are labels, not numbers, and ``rest`` that the outcome has more than
    two labels, so a family of an event reads the named one against all the others, or against
    the labels ``against`` names, leaving the rows of any other label out."""
    family = option["family"]
    choice: dict[str, Any] = {
        "family": family,
        "covariates": covs if option["adjusts_for_covariates"] else [],
    }
    if family in state.NEEDS_EVENT and event is not None and rest:
        into = against_rest_column(outcome, event)
        choice["transforms"] = [
            {
                "kind": "binarize",
                "variables": [outcome],
                "levels": [event],
                "into": into,
                **({"against": list(against)} if against else {}),
            }
        ]
        choice["outcome"] = into
        choice["event_level"] = "1"
    elif family in state.NEEDS_EVENT and event is not None:
        choice["event_level"] = event
    if option["outcome_transform"] == "scale_mean" and words:
        choice["transforms"] = [
            {"kind": "scale_mean", "variables": [outcome], "into": f"{outcome}_score"}
        ]
        choice["outcome"] = f"{outcome}_score"
    if per_step:
        choice["transforms"] = [*choice.get("transforms", []), per_step]
    if isinstance(contrast, list):
        choice["reference_level"] = contrast[0]
        if family in {f.value for f in families.TWO_LEVEL_EXPOSURE}:
            choice["population"] = [{"variable": exposure, "levels": contrast}]
    return choice


def _program(
    ws: Workspace,
    hid: str,
    option: dict[str, Any],
    ends: tuple[str, str],
    contrast: Any,
    covs: list[str],
    event: str | None,
    rows: dict[str, Any] | None,
) -> dict[str, Any]:
    """The program code builds for ``option``, with the agent's population filter when ``rows``
    holds one. A covariate the filter holds at one level adjusts for nothing and leaves the
    program (the filter already holds it fixed); the diagram keeps it."""
    exposure, outcome = ends
    if rows is not None and len(rows["filter"].get("levels") or []) == 1:
        covs = [c for c in covs if c != rows["filter"]["variable"]]
    per_step = (
        programs.per_step(ws, exposure)
        if contrast == PER_UNIT and ordered_form(ws, exposure, option["family"])
        else None
    )

    def choice() -> dict[str, Any]:
        # an outcome of whole-number levels is read as numbers as it stands; only word labels
        # would need a recode, which the researcher decides
        words = bool(word_labels(ws, outcome))
        rest = wb_families.against_rest(ws, hid)
        made = _choice(
            option,
            exposure,
            outcome,
            contrast,
            covs,
            event,
            per_step,
            words,
            rest,
            against_of(ws, hid),
        )
        if (made_from := derived.choice_of(ws, hid)) is not None:
            made["transforms"] = [derived.transform_of(made_from), *made.get("transforms", [])]
            if (floor := derived.floor_filter(made_from)) is not None:
                made["population"] = [*made.get("population", []), floor]
        if rows is not None:
            made["population"] = [*made.get("population", []), rows["filter"]]
        return made

    row = programs.build(ws, hid, choice())
    converges = option["family"] not in {f.value for f in programs.CONVERGENCE_FAMILIES}
    if not converges and (others := programs._other_families(ws, hid, row)):
        # a family that may not converge names the family code falls back on; code knows which fit
        fallback = [{"when": "not_converged", "use": others[0]}]
        row = programs.build(ws, hid, {**choice(), "fallbacks": fallback})
    return row


def program_problems(ws: Workspace, hid: str, row: dict[str, Any]) -> tuple[list[str], list[str]]:
    """The problems that make the program invalid, and the requirement problems that become gaps."""
    found = releases.level_problems(ws, hid, row) or programs.problems(
        ws, hid, row, None
    ) + programs.measure_problems(ws, hid, row)
    found = [*found, *constant_covariate_problems(hid, row)]
    required = [p for p in found if choices.requirement(p)]
    return [p for p in found if p not in required], required


def adjustment_problem(ws: Workspace, hid: str, family: str, columns: list[str]) -> str | None:
    if not columns or family in families.ADJUSTING:
        return None
    alternatives = [
        option["family"]
        for option in (ws.get(state.MENU) or {}).get(hid, [])
        if option["adjusts_for_covariates"]
    ]
    message = f"{family} does not estimate a contrast adjusted for {', '.join(columns)}."
    if alternatives:
        message += " Use change_family to choose a suitable model: " + ", ".join(alternatives)
    return message


def _dag(
    ctx: RunContext, ws: Workspace, h: dict[str, Any], covs: list[str]
) -> dict[str, Any] | None:
    """The diagram of a causal claim; ``None`` with the gap when the checks of the diagram
    refuse."""
    from logos_experiment_design.tools import design_tools

    hid, (exposure, outcome) = h["id"], (h["exposure"][0], h["outcome"][0])
    known = variables_of(ws)
    named = confounders_of(h)
    residual = [n for n in named if n not in known]
    barred = [n for n in named if n in known and barred_reason(ws, hid, n, outcome)]
    adjusting = [c for c in covs if c not in barred]
    nodes = [exposure, outcome, *adjusting, *barred]
    edges = [[exposure, outcome]]
    edges += [[c, t] for c in [*adjusting, *barred, *residual] for t in (exposure, outcome)]
    args = {
        "hypothesis_id": hid,
        "nodes": [{"name": n, "measured": True} for n in dict.fromkeys(nodes)]
        + [{"name": n, "measured": False} for n in residual],
        "edges": edges,
        "adjustment_set": adjusting,
        "residual_confounders": residual,
        "barred_confounders": barred,
    }
    held = next(t for t in design_tools() if t.tool.name == "set_dag")
    result = held.tool.run(ctx, held.tool.args(**args))
    if isinstance(result, dict) and "error" in result:
        state.add_gap(
            ws,
            DIAGRAM_NOT_BUILT,
            hid,
            say("diagram_not_built", hid=hid, error=result["error"]),
        )
        return None
    return mapping(ws, "dags").get(hid)


#: The gaps of a causal claim whose diagram code could not draw or that no longer holds: the
#: claim it allows is an association (``logos_analysis.finding.claim_inputs`` reads them).
DIAGRAM_NOT_BUILT, DIAGRAM_NOT_VALID = DIAGRAM_GAPS
#: The gap of a design whose twin draws its outcome from the outcome's range or labels, because no
#: release gives the outcome before the lock.
SYNTHETIC_OUTCOME = "synthetic_outcome"


def _diagram_gap(ws: Workspace, h: dict[str, Any]) -> None:
    """A causal claim whose stored diagram fails its checks on the design as built: the plan
    locks with it as a gap, and the claim stays an association."""
    hid = h["id"]
    dag = mapping(ws, "dags").get(hid)
    if h["claim_type"] != "causal" or dag is None:
        return
    if issues := dag_issues(ws, hid, dag):
        state.add_gap(
            ws,
            DIAGRAM_NOT_VALID,
            hid,
            say("diagram_not_valid", hid=hid, issue=issues[0]),
        )


def _rule(ctx: RunContext, ws: Workspace, h: dict[str, Any], option: dict[str, Any]) -> None:
    """The decision rule of the hypothesis: its direction, and the smallest effect that matters
    when the researcher stated one, at the question or as a record of their own words. The design
    does not invent a margin: without one the rule still lets the result be judged on its
    direction, and the plan names the gap."""
    from logos_experiment_design import sesoi_points  # noqa: PLC0415
    from logos_experiment_design.tools import margin  # noqa: PLC0415
    from logos_experiment_design.tools.decision import _release_spread  # noqa: PLC0415

    hid = h["id"]
    # the points of the range and the power at each stay in the plan whether or not the researcher
    # gave a margin: a result is read at each of them. The points rest on the released spread, which
    # an earlier margin question made only in the run that asked it: a build releases it itself.
    _release_spread(ctx, ws, hid)
    points = sesoi_points.sesoi_range(ws, hid)
    # the margin is read from the researcher's record; a build writes nothing of it
    statement = margin.read(ws, hid, ctx) or {}
    stated = statement.get("sesoi")
    has_margin = isinstance(stated, int | float) and stated > 0
    curve = sesoi_points.power_curve(ws, hid, points, float(stated) if has_margin else None)
    margin_state = ledger.margin_state(ws, hid)
    source = None
    by_agent = has_margin and statement.get("by") == "agent"
    if has_margin:
        source = _margin_source(ws, hid)
        state.drop_gaps(ws, "sesoi_not_set", hid)
    else:
        if margin_state == "asked_none":
            source = "the researcher stated no smallest effect that matters"
        state.add_gap(
            ws,
            "sesoi_not_set",
            hid,
            say("sesoi_not_set", hid=hid),
        )
    direction = h.get("prediction") if h.get("prediction") in DIRECTIONS else "!= 0"
    rule = {
        "sesoi": float(stated) if has_margin else None,
        "sesoi_source_kind": (
            "agent" if by_agent else "researcher" if has_margin else "not_stated"
        ),
        # who set the number and why, for the lock question and the result: the agent's proposal
        # stands until the researcher answers, and is never a record in their name
        **(
            {"sesoi_set_by": statement["by"], "sesoi_reason": statement["reason"]}
            if has_margin
            else {}
        ),
        "sesoi_state": margin_state,
        "sesoi_source": source,
        **({"sesoi_range": points} if points else {}),
        **({"power_curve": curve} if curve else {}),
        **({"sesoi_range_gap": gap} if (gap := sesoi_points.share_gap(ws, hid)) else {}),
        # where the researcher gave the margin when it is an earlier answer used again
        **(
            {"sesoi_carried": statement["carried"]}
            if has_margin and statement.get("carried")
            else {}
        ),
        "direction": direction,
        "label": "exploratory",
        "label_reason": NOT_MEASURED_YET
        if has_margin
        else "the power is not measured: no smallest effect that matters was stated",
    }
    put(ws, "decision_rules", {**mapping(ws, "decision_rules"), hid: rule}, Actor.code)


def refresh_power(ws: Workspace, hid: str) -> None:
    """Refresh the rule's power after a change to its release or Holm cutoff."""
    from logos_experiment_design import sesoi_points  # noqa: PLC0415

    rule = mapping(ws, "decision_rules").get(hid)
    if not rule:
        return
    curve = sesoi_points.power_curve(ws, hid, rule.get("sesoi_range") or [], rule.get("sesoi"))
    if curve:
        put(
            ws,
            "decision_rules",
            {**mapping(ws, "decision_rules"), hid: {**rule, "power_curve": curve}},
            Actor.code,
        )


def _margin_source(ws: Workspace, hid: str) -> str:
    """Where the margin comes from, in words: the researcher's value, and what code made of it
    when they stated it in another unit than the one the test reads (the share is of the rows
    read before the lock)."""
    from logos_experiment_design.tools import margin  # noqa: PLC0415

    statement = margin.read(ws, hid) or {}
    again = (
        f"; it is their answer {statement['carried']}, used again without asking"
        if statement.get("carried")
        else ""
    )
    if statement.get("by") == "agent":
        return f"the agent proposed it: {statement.get('reason') or 'no reason given'}"
    if said := margin_said(ws, hid):
        return f"the researcher stated {said}{again}"
    return f"the value the researcher stated{again}"


def _without_one(program: Any, card: Any, frame: Any, seed: int) -> str:
    """Which single adjustment column, left out, lets the program compute on the twin: code fits
    each and says so, and the agent chooses."""
    if not program.covariates:
        return say_problem("without_none")
    helps = []
    for name in program.covariates:
        rest = [c for c in program.covariates if c != name]
        try:
            fit = golden(program.model_copy(update={"covariates": rest}), card, frame, seed)
        except Exception:  # noqa: BLE001 - a fit that raises does not compute
            continue
        if "not_computed" not in fit["estimate"]:
            helps.append(name)
    if not helps:
        return say_problem("without_no_help")
    return say_problem("without_helps", helps=" or ".join(helps))


def _light_diagnosis(ctx: RunContext, ws: Workspace, hid: str) -> tuple[Any, Any] | None:
    """The twin and the golden output of the program of ``hid``; the card and the program when it
    computes, else ``None`` with the gap."""
    program = main_program(ws, hid)
    assert program is not None
    args = releases.relations_args(ws, program.model_dump(mode="json"))
    reason = releases.release_missing(ctx, ws, [args])
    refresh_power(ws, hid)
    if reason:
        state.add_gap(ws, "diagnosis_not_done", hid, say("twin_not_built", hid=hid, reason=reason))
        return None
    release = releases.find_release(ws, args)
    assert release is not None
    try:
        answer = releases.twin_answer(ws, release["id"], outcome_sources(program))
    except ValueError as error:  # an outcome with no range and no labels cannot be drawn
        state.add_gap(ws, "diagnosis_not_done", hid, say("twin_not_built", hid=hid, reason=error))
        return None
    if made := answer.get("synthetic"):
        state.add_gap(
            ws,
            SYNTHETIC_OUTCOME,
            hid,
            say("synthetic_outcome", hid=hid, made=", ".join(made)),
        )
    limits, seed = limits_of(ws), ctx.settings.golden_seed
    card = twin.twin_card(answer, ws.get("variables"), limits.min_cell)
    n = twin_size(ws, int(answer["complete"]))
    kept = answer.get("complete_within")
    if kept is not None:
        exposures = releases.exposures_of_all(ws)
        sent = program.model_copy(
            update={"population": [f for f in program.population if f.variable not in exposures]}
        )
        n = _rows_to_draw(sent, card, answer, n, int(kept), seed)
    frame = twin.draw_twin(answer, card, n, seed)
    found = golden(program, card, frame, seed)
    if "not_computed" in found["estimate"]:
        state.add_gap(
            ws,
            "diagnosis_not_done",
            hid,
            say(
                "program_not_computed",
                hid=hid,
                reason=found["estimate"]["not_computed"],
                rest=_without_one(program, card, frame, seed),
            ),
        )
        return None
    rule = mapping(ws, "decision_rules").get(hid)
    entry = {
        LIGHT: True,
        "program_sha256": programs.sha(program),
        "sesoi": rule["sesoi"] if rule else None,
        "direction": rule["direction"] if rule else None,
        "alpha": diagnosis_alpha(ws, hid),
        "metric": families.metric_of(program.family),
        "golden": found,
        "power": {"n": int(kept) if kept is not None else n},
        "twin": {
            "releases": [release["id"]],
            "n": n,
            "seed": seed,
            "fidelity": twin_fidelity(program, frame, answer),
            "scope": twin_scope(light=True),
            "relations": RELATIONS_TEXT,
        },
        "notes": ["the light diagnosis holds the twin and the golden output, and no power"],
    }
    put(ws, "diagnosis", {**mapping(ws, "diagnosis"), hid: entry}, Actor.code)
    return card, program


def _signed(part: dict[str, Any]) -> float:
    return -float(part["abs"]) if part["negative"] else float(part["abs"])


def _measured_before(ws: Workspace, hid: str) -> dict[str, Any] | None:
    """The power diagnosis this stage run already made of the design ``hid`` has now: the same
    program, smallest effect, direction and level. The rows, the seed and the settings of a stage
    run do not change, so measuring again would give the same entry after the same minutes. None
    when the design or what it is judged on differs from every diagnosis made."""
    program = main_program(ws, hid)
    rule = mapping(ws, "decision_rules").get(hid) or {}
    if program is None:
        return None
    now = (programs.sha(program), rule.get("sesoi"), rule.get("direction"))
    for earlier in reversed(ws.versions("diagnosis")):
        entry = (earlier or {}).get(hid)
        if (
            entry
            and not entry.get(LIGHT)
            and (entry.get("program_sha256"), entry.get("sesoi"), entry.get("direction")) == now
            and entry.get("alpha") == diagnosis_alpha(ws, hid)
        ):
            return entry
    return None


def _reuse_measured(ws: Workspace, hid: str) -> bool:
    """Put back the power this stage run already measured for the design ``hid`` has now, with the
    label it allows; False when this design was never measured."""
    if (entry := _measured_before(ws, hid)) is None:
        return False
    put(ws, "diagnosis", {**mapping(ws, "diagnosis"), hid: entry}, Actor.code)
    _settle(ws, hid, entry)
    return True


def _settle(ws: Workspace, hid: str, entry: dict[str, Any]) -> None:
    """The label the measured power allows; a label that stays exploratory still loses the reason
    that said the power was not measured yet."""
    settle_label(ws, hid, entry)
    rules = mapping(ws, "decision_rules")
    rule = rules.get(hid)
    if rule and rule.get("label_reason") == NOT_MEASURED_YET:
        reason = label_reason(ws, hid, rule)
        put(ws, "decision_rules", {**rules, hid: {**rule, "label_reason": reason}}, Actor.code)


def unmeasured(ws: Workspace) -> list[str]:
    """The hypotheses whose design has a stated smallest effect and only a light diagnosis, and
    whose power measure has not failed: what code measures before the lock question."""
    rules, failed = mapping(ws, "decision_rules"), state.gaps_of(ws)
    return [
        hid
        for hid, entry in mapping(ws, "diagnosis").items()
        if entry.get(LIGHT)
        and (rules.get(hid) or {}).get("sesoi") is not None
        and not any(g["kind"] == "power_not_measured" and g["field"] == hid for g in failed)
    ]


def measure_powers(ctx: RunContext, ws: Workspace, hids: list[str]) -> None:
    """Measure the power of the designs of ``hids`` that are not measured yet, then keep the gap
    that names the light diagnoses in step."""
    for hid in hids:
        if hid in unmeasured(ws):
            _power_diagnosis(ctx, ws, hid)
    sync_diagnosis_gap(ws)


def _power_diagnosis(ctx: RunContext, ws: Workspace, hid: str) -> None:
    """Measure what the design of ``hid`` can do at the smallest effect the researcher stated:
    power, false positives, coverage and bias on fresh twins. The label of the hypothesis then
    follows from the measured power, and the plan states the smallest effect the design detects.
    A diagnosis that cannot run leaves the light one with the reason as a gap."""
    if _reuse_measured(ws, hid):
        return
    plan = _needed(ws, [hid])
    reason = _release_all(ctx, ws, plan)
    if reason is None:
        ctx.emit(
            PROGRESS,
            {
                "phase": "power",
                "hypothesis_id": hid,
                "seconds_cap": ctx.settings.diagnosis_seconds,
            },
            narrate(
                ctx,
                PROGRESS,
                f"Measuring on simulated tables what the design of {hid} can detect at the "
                f"stated effect; this takes up to {round(ctx.settings.diagnosis_seconds / 60)} "
                "minutes",
                hid=hid,
                minutes=round(ctx.settings.diagnosis_seconds / 60),
            ),
            check=False,
        )
        try:
            entry = _diagnose_one(ctx, ws, hid, plan[hid])
        except (DiagnosisError, StepError) as exc:
            reason = str(exc)
        else:
            put(ws, "diagnosis", {**mapping(ws, "diagnosis"), hid: entry}, Actor.code)
            _settle(ws, hid, entry)
            return
    state.add_gap(
        ws,
        "power_not_measured",
        hid,
        say("power_not_measured", hid=hid, reason=reason),
    )


def sync_diagnosis_gap(ws: Workspace) -> None:
    """Keep the gap that says the diagnosis is light in step with the designs: it names the
    hypotheses whose power was not measured, says why for each, and goes when every design has a
    measured power."""
    light = [hid for hid, entry in mapping(ws, "diagnosis").items() if entry.get(LIGHT)]
    built = set(mapping(ws, "programs"))
    missing = sorted({*light, *(built - set(mapping(ws, "diagnosis")))})
    if not missing and built:
        state.drop_gaps(ws, "diagnosis_not_done", "design_diagnosis")
        return
    due = set(unmeasured(ws))
    later = [hid for hid in missing if hid in due]
    unstated = [hid for hid in missing if hid not in due]
    why = [
        *([say("power_later", hids=", ".join(later))] if later else []),
        *([say("power_unstated", hids=", ".join(unstated))] if unstated else []),
    ]
    state.add_gap(
        ws,
        "diagnosis_not_done",
        "design_diagnosis",
        say(
            "diagnosis_light" if missing else "diagnosis_light_all",
            who=", ".join(missing),
            why="; ".join(why or [say("power_none_stated")]),
        ),
    )


def _first_answer(ctx: RunContext, ws: Workspace, hid: str, card: Any, program: Any) -> None:
    """The estimate and its interval on the exploration rows, labelled as such, with no p-value."""
    split = releases.rows_arg(ws)
    if split is None:
        state.add_gap(
            ws,
            state.NO_EXPLORATION_ROWS,
            hid,
            say("no_split", hid=hid),
        )
        return
    try:
        stored = _exploration_estimate(ctx, ws, split, card, program)
    except StepError as exc:
        state.add_gap(
            ws, state.FIRST_ANSWER_NOT_COMPUTED, hid, say("first_answer_failed", hid=hid, error=exc)
        )
        return
    if "reason" in stored:
        empty = stored.pop("no_rows", False)
        kind = state.NO_EXPLORATION_ROWS if empty else state.FIRST_ANSWER_NOT_COMPUTED
        text = say(
            "no_first_answer", hid=hid, reason=PLAIN_WORDS.get(stored["reason"], stored["reason"])
        )
        if not empty:
            # the confirmation rows are read once: a design that fails on real rows now is likely
            # to fail on them too, and the test is then spent with no result
            text += say(
                "first_answer_tail", rest=_computes_without_one(ctx, ws, split, card, program)
            )
        state.add_gap(ws, kind, hid, text)
    ws.put(state.FIRST_ANSWERS, {**(ws.get(state.FIRST_ANSWERS) or {}), hid: stored}, Actor.code)


def refresh_cohort_diagnosis(ctx: RunContext, ws: Workspace, hid: str) -> None:
    """Rebuild the twin and first answer when a comparison changes the main program's rows, and
    the forecast of each rival test whose rows changed."""
    refresh_forecasts(ctx, ws, hid)
    if current_diagnosis(ws, hid) is not None or main_program(ws, hid) is None:
        return
    for name in ("diagnosis", state.FIRST_ANSWERS, state.TRIED):
        held = mapping(ws, name)
        if hid in held:
            put(ws, name, {key: value for key, value in held.items() if key != hid}, Actor.code)
    for kind in (
        "diagnosis_not_done",
        "power_not_measured",
        SYNTHETIC_OUTCOME,
        state.NO_EXPLORATION_ROWS,
        state.FIRST_ANSWER_NOT_COMPUTED,
    ):
        state.drop_gaps(ws, kind, hid)
    made = _light_diagnosis(ctx, ws, hid)
    rules = mapping(ws, "decision_rules")
    if rule := rules.get(hid):
        reason = NOT_MEASURED_YET if rule.get("sesoi") is not None else label_reason(ws, hid, rule)
        put(
            ws,
            "decision_rules",
            {**rules, hid: {**rule, "label": "exploratory", "label_reason": reason}},
            Actor.code,
        )
    if made is not None:
        _first_answer(ctx, ws, hid, *made)
        _reuse_measured(ws, hid)
        # the tried designs went with the old rows; the researcher still sees what adjusting changes
        program = main_program(ws, hid)
        if program is not None and program.covariates and releases.rows_arg(ws) is not None:
            try_adjustment(ctx, ws, hid, [], "code")
    sync_diagnosis_gap(ws)


def _computes_without_one(
    ctx: RunContext, ws: Workspace, split: dict[str, Any], card: Any, program: Any
) -> str:
    """Which single adjustment column, left out, lets the program compute on the exploration rows:
    code fits each, keeps no estimate, and the agent chooses."""
    if not program.covariates:
        return say_problem("without_none")
    helps = []
    for name in program.covariates:
        rest = [c for c in program.covariates if c != name]
        try:
            found = _exploration_estimate(
                ctx, ws, split, card, program.model_copy(update={"covariates": rest})
            )
        except StepError:
            continue
        if "reason" not in found:
            helps.append(name)
    if not helps:
        return say_problem("without_no_help")
    return say_problem("without_helps", helps=" or ".join(helps))


def _exploration_estimate(
    ctx: RunContext, ws: Workspace, split: dict[str, Any], card: Any, program: Any
) -> dict[str, Any]:
    """The estimate of ``program`` and its interval on the exploration rows, with no p-value; a
    program that does not compute there gives its reason instead."""
    args = {
        "program": program.model_dump(mode="json"),
        "card": card.model_dump(mode="json"),
        "split": {
            k: split[k]
            for k in ("seed_sha256", "fractions", "unit_column", "outcomes", "copy_rule")
            if k in split
        },
        "seed": ctx.settings.golden_seed,
    }
    job_id, answers = releases.ask(ctx, ws, [args], op="estimate")
    found = (answers[0] if answers else {}).get("estimate") or {}
    stored: dict[str, Any] = {
        "label": EXPLORATION,
        "job_id": job_id,
        "program_sha256": programs.sha(program),
    }
    if "metric" in found:
        return stored | {
            "metric": found["metric"],
            "estimate": _signed(found["value"]),
            "ci_low": _signed(found["ci_low"]),
            "ci_high": _signed(found["ci_high"]),
            "n_used": found["n_used"],
            "n_rows": found["n_rows"],
        }
    reason = found.get("reason") or "the program does not compute on the exploration rows"
    return stored | {"reason": reason, **({"no_rows": True} if found.get("n_rows") == 0 else {})}


#: The most columns of unconfirmed timing code tries by itself for one hypothesis, the ones most
#: related to the exposure first.
MOST_TRIED_BY_CODE = 4


def explore_row(
    ctx: RunContext, ws: Workspace, hid: str, row: dict[str, Any], split: dict[str, Any]
) -> dict[str, Any]:
    """The estimate of the program ``row`` on the exploration rows, or ``{"error": reason}``."""
    invalid, _ = program_problems(ws, hid, row)
    if invalid:
        return {"error": invalid[0]}
    args = releases.relations_args(ws, row)
    if reason := releases.release_missing(ctx, ws, [args]):
        return {"error": f"the table could not be described for this design: {reason}"}
    release = releases.find_release(ws, args)
    assert release is not None
    try:
        answer = releases.twin_answer(ws, release["id"], outcome_sources(row))
    except ValueError as error:  # an outcome with no range and no labels cannot be drawn
        return {"error": f"the table could not be described for this design: {error}"}
    card = twin.twin_card(answer, ws.get("variables"), limits_of(ws).min_cell)
    try:
        found = _exploration_estimate(ctx, ws, split, card, IndexedExperiment.model_validate(row))
    except StepError as exc:
        return {"error": f"the estimate failed: {exc}"}
    found.pop("no_rows", None)
    return found


def try_adjustment(
    ctx: RunContext, ws: Workspace, hid: str, columns: list[str], by: str
) -> dict[str, Any]:
    """The answer the design of ``hid`` gives on the exploration rows when it adjusts for
    ``columns`` and nothing else, kept in the ledger of tried designs. The plan does not change:
    the entry shows what the adjustment of the plan changes. ``by`` is who asked, code or agent.
    A design that cannot be tried gives ``{"error": reason}`` and leaves no entry."""
    held = mapping(ws, "programs").get(hid)
    split = releases.rows_arg(ws)
    if held is None or split is None:
        return {"error": f"{hid} has no design or the table has no exploration rows"}
    row = programs.versioned(on_common_rows(ws, hid, {**held, "covariates": list(columns)}))
    found = explore_row(ctx, ws, hid, row, split)
    if "error" in found:
        return found
    entry = {"covariates": list(columns), "by": by, **found}
    tried = dict(ws.get(state.TRIED) or {})
    kept = [e for e in tried.get(hid, []) if e["covariates"] != entry["covariates"]]
    ws.put(state.TRIED, {**tried, hid: [*kept, entry]}, Actor.code)
    return entry


def _sample_lines(ws: Workspace, hid: str, row: dict[str, Any]) -> None:
    """What the main set reads of the rows, as decided lines: the complete-case rows of the main
    set and of each design tried beside it (a covariate with a missing value takes its row out of
    that design alone), and the limit when the smaller arm has too few rows for each parameter."""
    first = (ws.get(state.FIRST_ANSWERS) or {}).get(hid) or {}
    if "n_used" in first:
        lang = ws.ctx.language
        reads = {
            ", ".join(e["covariates"]) or lines_words.line("no_adjustment", lang): e["n_used"]
            for e in (ws.get(state.TRIED) or {}).get(hid, [])
            if "n_used" in e
        }
        beside = "; ".join(f"{k}: {n}" for k, n in reads.items())
        differ = any(n != first["n_used"] for n in reads.values())
        ws.note_decided(
            lines_words.line(
                "complete_cases", lang, hid=hid, used=first["n_used"], rows=first.get("n_rows")
            )
            + (lines_words.line("complete_beside", lang, beside=beside) if beside else "")
            + lines_words.line("complete_differ" if differ else "complete_same", lang)
        )
        wide = set(adjustment.wide_set(ws, row))
        used = next(
            (
                e["n_used"]
                for e in (ws.get(state.TRIED) or {}).get(hid, [])
                if set(e["covariates"]) == wide and "n_used" in e
            ),
            None,
        )
        if used is not None and used < first["n_used"]:
            # counted on the exploration rows: the confirmation rows are not read before the unseal
            ws.note_decided(
                f"{hid}: the wide adjustment reads n={used} exploration rows (fewer than the main "
                "set because of missing data in the columns it adds)"
            )
    thin = adjustment.rows_per_parameter(ws, hid, row)
    if thin is not None and thin < adjustment.MIN_ROWS_PER_PARAMETER:
        state.add_gap(
            ws,
            "few_rows_per_parameter",
            f"{hid}.rows",
            say(
                "few_rows_per_parameter",
                hid=hid,
                thin=f"{thin:.1f}",
                floor=adjustment.MIN_ROWS_PER_PARAMETER,
                name=adjustment.MINIMAL_SET,
            ),
        )


def _floor_rule(ws: Workspace, h: dict[str, Any], row: dict[str, Any]) -> dict[str, Any]:
    """The program with the rule that leaves out the 0s of its outcome that the researcher read as
    missing at the Dataset stage (the 0s where a column measured earlier is above 0). The rule is
    theirs, set before the lock from their own answer, so it is fixed before any confirmation row is
    read; the main program reads without those rows and the Execution stage's doubt fork reads
    with them."""
    known = variables_of(ws)
    typed = ws.get("floor_choices") or {}
    rules = []
    for f in ws.get("outcome_floors") or []:
        column = f["column"]
        if column not in row["outcome"] or column not in known:
            continue
        # the columns the researcher typed replace the ones of the question they answered; a
        # "keep" answer sets no rule unless they typed one
        said = typed.get(column)
        if not said and f.get("status") == "keep":
            continue
        named = [c for c in (said["earlier"] if said else f["earlier"]) if c in known]
        rule = {
            "variable": column,
            "value": 0.0,
            "when_above": named,
            "source": f"outcome_floor:{column}",
        }
        words = f"; they wrote {said['words']!r}" if said else ""
        if named:
            rules.append(rule)
            answered = (
                "they answered 'keep' at the data step and then wrote "
                f"{said['words']!r}, so they read the 0s of {column} where {' or '.join(named)} "
                "is above 0 as missing"
                if f.get("status") == "keep"
                else f"the researcher read the 0s of {column} where {' or '.join(named)} is above "
                f"0 as missing (their answer to the question that named {' and '.join(named)}"
                f"{words})"
            )
            reason = f"{answered}, so the main program leaves those rows out"
            if not said:
                reason = (
                    f"code set this rule from the researcher's answer at the data step: {reason}"
                )
        elif said:
            reason = (
                f"the researcher wrote {said['words']!r}: no column, so the 0s of {column} stay "
                "real values in the main program and the doubt fork leaves them out"
            )
        else:
            continue
        ledger.write(
            ws,
            kind=ROWS_KEPT,
            subject=ledger.left_out_subject(h["id"], f"floor:{column}"),
            value={"drop_rows": [rule] if named else []},
            # the columns they typed are theirs; a rule code drew from their data-step answer is
            # code's, standing on that answer, and they approve it at the lock (approve_floor_rules)
            by="researcher" if said else "code",
            derived=True,
            reason=reason,
            evidence_refs=[rule["source"], *ledger.pair_ref(h)],
            # the words they typed at the lock note are the answer the rule rests on
            **(
                {
                    "answer_ref": "quote:floor_choices",
                    "said": said["words"],
                    "quote": said["words"],
                }
                if said
                else {}
            ),
        )
    return {**row, "drop_rows": rules} if rules else row


def _missing_codes_rule(ws: Workspace, h: dict[str, Any], row: dict[str, Any]) -> dict[str, Any]:
    """The program with the rule that reads as missing the codes of its outcome, exposure and
    covariates that the researcher read as missing at the Dataset stage (``suspect_code`` answers
    of ``missing``). Code applies their answer as it is: it sets the rule before the lock, from
    their answer alone, so it is fixed before any confirmation row is read. A ``keep`` answer and
    a column the program does not read set no rule."""
    known = variables_of(ws)
    read = {*row["outcome"], *row["exposure"], *row.get("covariates", [])}
    rules = []
    for a in ws.get("missing_code_answers") or []:
        column = a["column"]
        variable = known.get(column) or {}
        if column not in read or not (
            variable.get("type") == "numeric" or variable.get("measure") in NUMERIC_MEASURES
        ):
            continue
        rule = {"variable": column, "codes": list(a["codes"]), "source": f"suspect_code:{column}"}
        rules.append(rule)
        shown = ", ".join(f"{c:g}" for c in rule["codes"])
        ledger.write(
            ws,
            kind=ROWS_KEPT,
            subject=ledger.left_out_subject(h["id"], f"codes:{column}"),
            value={"missing_codes": [rule]},
            # their answer is a fact of the file they gave at the data step; code applies it, and
            # they approve the rule shown at the lock (approve_floor_rules)
            by="code",
            derived=True,
            reason=(
                f"code set this rule from the researcher's answer at the data step: they read "
                f"{shown} in {column} as missing, so the main program reads those cells as "
                "missing"
            ),
            evidence_refs=[rule["source"], *ledger.pair_ref(h)],
        )
    return {**row, "missing_codes": rules} if rules else row


def _missing_codes_line(ctx: RunContext, ws: Workspace, hid: str, row: dict[str, Any]) -> None:
    """A decided line with the cells the missing-code rule takes out of the main program. It is
    counted on the exploration rows: the confirmation rows are not read before the unseal."""
    split = releases.rows_arg(ws)
    first = (ws.get(state.FIRST_ANSWERS) or {}).get(hid) or {}
    if not row.get("missing_codes") or split is None or "n_used" not in first:
        return
    without = explore_row(ctx, ws, hid, {**row, "missing_codes": []}, split)
    if "n_used" not in without:
        return
    for rule in row["missing_codes"]:
        shown = ", ".join(f"{c:g}" for c in rule["codes"])
        ws.note_decided(
            f"{hid}: reads {shown} in {rule['variable']} as missing (your answer at the data "
            f"step): {without['n_used'] - first['n_used']} of {without['n_used']} exploration "
            f"rows leave the main program, so n={first['n_used']}. The confirmation count is "
            "shown after the unseal."
        )


def _floor_line(ctx: RunContext, ws: Workspace, hid: str, row: dict[str, Any]) -> None:
    """A decided line with the rows the floor rule leaves out of the main program. It is counted
    on the exploration rows: the confirmation rows are not read before the unseal."""
    split = releases.rows_arg(ws)
    first = (ws.get(state.FIRST_ANSWERS) or {}).get(hid) or {}
    if not row.get("drop_rows") or split is None or "n_used" not in first:
        return
    without = explore_row(ctx, ws, hid, {**row, "drop_rows": []}, split)
    if "n_used" not in without:
        return
    kept = {f["column"] for f in ws.get("outcome_floors") or [] if f.get("status") == "keep"}
    for rule in row["drop_rows"]:
        column = rule["variable"]
        if column in kept:
            ws.note_decided(
                f"{hid}: you changed your 'keep' answer at the data step to 'exclude' for "
                f"{column} = 0: it drops the rows where {column} = 0 when "
                f"{' or '.join(rule['when_above'])} > 0, {without['n_used'] - first['n_used']} of "
                f"{without['n_used']} exploration rows, so n={first['n_used']}; the doubt fork "
                f"reads them. To change the columns, write 'floor {column}: G1' in the lock note, "
                f"or 'floor {column}: none'. The confirmation count is shown after the unseal."
            )
            continue
        ws.note_decided(
            f"{hid}: drops the rows where {column} = 0 when {' or '.join(rule['when_above'])} > 0 "
            f"(your 'exclude' answer at the data step): {without['n_used'] - first['n_used']} of "
            f"{without['n_used']} exploration rows, so n={first['n_used']}; the doubt fork reads "
            f"them. To change the columns, write 'floor {column}: G1' in the lock note, or "
            f"'floor {column}: none'. The confirmation count is shown after the unseal."
        )


def build_hypothesis(
    ctx: RunContext,
    ws: Workspace,
    h: dict[str, Any],
    family: str,
    placed: tuple[str, ...] = (),
) -> None:
    """Make every part of the design of ``h`` for ``family``; the parts that fail are gaps."""
    hid = h["id"]
    h = derived.view(ws, h)
    ends = _single(h)
    option = next(
        (o for o in (ws.get(state.MENU) or {}).get(hid, []) if o["family"] == family), None
    )
    if ends is None or option is None:
        state.add_gap(
            ws,
            "design_not_built",
            hid,
            say("design_multi_ends", hid=hid),
        )
        return
    exposure, outcome = ends
    contrast = _contrast(ctx, ws, hid, exposure, family)
    if contrast is None:
        state.add_gap(
            ws,
            "design_not_built",
            hid,
            say("design_groups_unlisted", hid=hid, exposure=exposure),
        )
        return
    # ``placed``: the columns the researcher placed before the exposure in the timing question
    base = [*covariates.default_of(ws, hid), *placed]
    covs = list(dict.fromkeys([*base, *_rivals(ws, h, exposure, outcome)]))
    # the hypothesis agent's confounders are premises with a reason for every claim type; one
    # whose order nobody confirmed enters on the order in force (``ledger.standing_orders``)
    named = [
        n
        for n in confounders_of(h)
        if n in variables_of(ws) and not barred_reason(ws, hid, n, outcome)
    ]
    # a column fixed before the exposure that no judgment rules out enters on the ground the
    # exploration rows give it, as a stated premise; the design without it stays a comparison
    premises.read(ctx, ws, hid)
    grounded = [n for n in premises.entering(ws, hid) if not barred_reason(ws, hid, n, outcome)]
    # a column the researcher called a mediator or a collider enters only on their own answer
    covs = [
        c
        for c in dict.fromkeys([*covs, *named, *grounded])
        if ledger.barred_by_role(ws, hid, c) is None
    ]
    chosen_set = (ws.get(state.ADJUSTMENT) or {}).get(hid)
    # the set the researcher approved at the lock of an earlier run is the start of this one, so a
    # re-run does not choose again; the agent's own call of set_adjustment replaces it only when
    # the researcher asked for that, else its set is a fork (``family._beside_approved``)
    approved = None if chosen_set is not None else ledger.approved_set(ws, hid)
    refused: dict[str, str] = {}
    if chosen_set is not None or approved is not None:
        proposed = chosen_set["covariates"] if chosen_set is not None else approved
        covs = []
        for c in proposed or []:
            # a column the exposure could have changed (confirmed after it) is never in main
            if (why := barred_reason(ws, hid, c, outcome)) is None:
                covs.append(c)
            else:
                refused[c] = why
                ws.note_decided(
                    lines_words.line(
                        "left_out_after",
                        ws.ctx.language,
                        hid=hid,
                        column=c,
                        why=lines_words.reason(why, ws.ctx.language),
                    )
                )
        if approved is not None:
            ws.note_decided(
                lines_words.line(
                    "set_carried",
                    ws.ctx.language,
                    hid=hid,
                    columns=", ".join(covs) or lines_words.line("no_column", ws.ctx.language),
                )
            )
    if (made := derived.choice_of(ws, hid)) is not None:
        # the columns the exposure is made from are the exposure under their own names, and the
        # copy check reads a column of the table, which the derived exposure is not
        covs = [c for c in covs if c not in made["variables"]]
    else:
        covs = collinearity.without_copies(ctx, ws, hid, exposure, covs)
    estimand = _estimand(ws, h, option, contrast)
    if found := estimand_problems(ws, hid, estimand):
        state.add_gap(ws, "design_not_built", hid, found[0])
        return
    put(ws, "estimands", {**mapping(ws, "estimands"), hid: estimand}, Actor.code)
    fields = _protocol(h, contrast, covs)
    if found := protocol_problems(ws, hid, fields):
        state.add_gap(ws, "protocol_not_built", hid, found[0])
    else:
        put(ws, "protocols", {**mapping(ws, "protocols"), hid: fields}, Actor.code)
    program_covs = covs if option["adjusts_for_covariates"] else []
    _rival_limits(ws, h, program_covs)
    _common_cause_limits(ws, h, program_covs)
    _proposal_limits(ws, h, refused)
    if h["claim_type"] == "causal":
        _dag(ctx, ws, h, covs)
    if covs and not option["adjusts_for_covariates"]:
        state.add_gap(
            ws,
            "family_ignores_covariates",
            hid,
            say("family_ignores_covariates", hid=hid, family=family, columns=", ".join(covs)),
        )
    event = (ws.get(state.EVENTS) or {}).get(hid)
    # the rows the agent chose: every computation of the design (the first answer, the twin, the
    # comparison designs, the negative control, the confirmation run, the second path) reads them
    # from the program
    rows = population_choice(ws, hid)
    row = _program(ws, hid, option, (exposure, outcome), contrast, program_covs, event, rows)
    if rows is not None and (why := choices.population_problem(ws, hid, row)):
        bare = _program(ws, hid, option, (exposure, outcome), contrast, program_covs, event, None)
        if choices.population_problem(ws, hid, bare) is None:
            # the agent's rows do not hold on this design: it is built on every row and the
            # record stays, so a later rebuild on which they hold applies them again
            state.add_gap(
                ws,
                state.CHOICE_NOT_APPLIED,
                f"{hid}.population",
                say("choice_population", hid=hid, why=why),
            )
            row = bare
    row = _floor_rule(ws, h, row)
    row = _missing_codes_rule(ws, h, row)
    invalid, required = program_problems(ws, hid, row)
    for problem in required:
        state.add_gap(
            ws,
            "population_not_filtered",
            hid,
            say("population_not_filtered", problem=problem),
        )
    if invalid:
        state.add_gap(ws, "design_not_built", hid, invalid[0])
        return
    put(ws, "programs", {**mapping(ws, "programs"), hid: row}, Actor.code)
    _diagram_gap(ws, h)
    _population_order_limits(ws, hid, row)
    # with an entry code adds its comparison designs to the plan (no adjustment, every column that
    # may adjust, a column of unconfirmed timing moved) and the plan states the timing limit; the
    # entry holds the agent's own forks and negative control that hold on this program
    choices.apply_robustness(ws, hid)
    _rule(ctx, ws, h, option)
    # the parts of the design as the program holds them, each a record with who chose it
    ledger.sync(ws, hid)
    made = _light_diagnosis(ctx, ws, hid)
    if made is not None:
        _first_answer(ctx, ws, hid, *made)
        _floor_line(ctx, ws, hid, row)
        _missing_codes_line(ctx, ws, hid, row)
        if row["covariates"] and releases.rows_arg(ws) is not None:
            # the same design with no adjustment, so the researcher sees what adjusting changes
            try_adjustment(ctx, ws, hid, [], "code")
        if releases.rows_arg(ws) is not None:
            # the same design with each column of unconfirmed timing added: whether the answer
            # hangs on an order nobody confirmed is known before the lock, not after the unseal
            for column in timing.unconfirmed_columns(ws, hid)[:MOST_TRIED_BY_CODE]:
                try_adjustment(ctx, ws, hid, [*row["covariates"], column], "code")
            # the comparisons the plan holds, on the exploration rows: the foreseen claim of the
            # plan states the estimate under each
            for columns in outlook.needed(ws, hid):
                try_adjustment(ctx, ws, hid, columns, "code")
            # the wide adjustment keeps its own complete cases: its rows are counted here
            if (wide := adjustment.wide_set(ws, row)) and set(wide) != set(row["covariates"]):
                try_adjustment(ctx, ws, hid, wide, "code")
            _sample_lines(ws, hid, row)
        if (mapping(ws, "decision_rules").get(hid) or {}).get("sesoi") is not None:
            # the power is measured for the design that is locked, not after every answer; a
            # design this stage run measured already keeps its power
            _reuse_measured(ws, hid)
    refresh_forecasts(ctx, ws, hid)
    sync_diagnosis_gap(ws)


def clear(ws: Workspace, hid: str) -> None:
    """Take away what ``build_hypothesis`` made for ``hid`` and the gaps it left, before it is
    built again for another family."""
    for name in (
        "estimands",
        "protocols",
        "dags",
        "programs",
        "robustness",
        "decision_rules",
        "diagnosis",
    ):
        kept = {k: v for k, v in mapping(ws, name).items() if k != hid}
        if kept != mapping(ws, name):
            put(ws, name, kept, Actor.code)
    answers = {k: v for k, v in (ws.get(state.FIRST_ANSWERS) or {}).items() if k != hid}
    ws.put(state.FIRST_ANSWERS, answers, Actor.code)
    if hid in (ws.get(state.TRIED) or {}):
        # an entry is read against the design it was tried beside
        kept = {k: v for k, v in ws.get(state.TRIED).items() if k != hid}
        ws.put(state.TRIED, kept, Actor.code)
    ws.put(
        state.GAPS,
        [
            g
            for g in state.stored_gaps(ws)
            if not (g["field"] == hid or g["field"].startswith(f"{hid}."))
        ],
        Actor.code,
    )


def build_all(ctx: RunContext, ws: Workspace, chosen: dict[str, str]) -> None:
    """Build every hypothesis that has a family. A family that does not adjust, for an exposure
    the screen found related to columns the timeline does not place, stays: the plan states the
    columns it leaves unadjusted and proposes a family that adjusts (``unadjusted_notes``)."""
    for h in hypotheses_of(ws):
        if h["id"] in chosen:
            build_hypothesis(ctx, ws, h, chosen[h["id"]])


def rebuild_after_timing(ctx: RunContext, ws: Workspace) -> None:
    """Build every design again once the researcher answered the timing question. The columns the
    answer put into a program stay in it, and a rival's column the timeline now places before the
    exposure joins the adjustment."""
    for h in hypotheses_of(ws):
        rebuild(ctx, ws, h)


def rebuild(ctx: RunContext, ws: Workspace, h: dict[str, Any]) -> None:
    """Build the design of one hypothesis again with its family and the columns already in its
    program, after an answer of the researcher changed what the design rests on."""
    hid = h["id"]
    family = ((ws.get(state.KEY) or {}).get("families") or {}).get(hid)
    if family is None:
        return
    kept = tuple((mapping(ws, "programs").get(hid) or {}).get("covariates") or [])
    clear(ws, hid)
    build_hypothesis(ctx, ws, h, family, kept)


add_words(
    "vi",
    anchored=[
        (
            re.compile(
                r"^not applied, so nothing is locked: ('floor [^']*') has nothing to change: the "
                r"data step found no 0s of (\w+) worth asking about; if you know there are, send "
                r"the data step back with a note; the researcher fixes it$",
                re.M,
            ),
            lambda m: (
                f"chưa áp dụng nên chưa khóa gì: {m[1]}: bước dữ liệu không thấy giá trị 0 đáng "
                f"hỏi ở {m[2]}; nếu bạn biết có, hãy gửi lại bước dữ liệu kèm ghi chú"
            ),
        ),
        (
            re.compile(
                r"^(H\d+): you changed your 'keep' answer at the data step to 'exclude' for "
                r"(\w+) = 0: it drops the rows where \w+ = 0 when ([^\n]+?) > 0, (\d+) of (\d+) "
                r"exploration rows, so n=(\d+); [^\n]*$",
                re.M,
            ),
            lambda m: (
                f"{m[1]}: bạn đổi từ 'giữ' sang 'loại' cho {m[2]} = 0: loại các dòng {m[2]} = 0 "
                f"khi {m[3].replace(' or ', ' hoặc ')} > 0, {m[4]} trên {m[5]} dòng khám phá, "
                f"còn n={m[6]}; nhánh nghi ngờ đọc cả các dòng đó. Muốn đổi cột, hãy gõ "
                f"`cột sàn {m[2]}: G1` hoặc `cột sàn {m[2]}: không` trong ghi chú khóa. Số dòng "
                "của phần xác nhận được hiện sau khi mở niêm phong."
            ),
        ),
        (
            re.compile(r"^(H\d+): the time of (\w+) against (\w+) is not confirmed$", re.M),
            lambda m: f"{m[1]}: thời điểm của {m[2]} so với {m[3]} chưa được xác nhận",
        ),
        (
            re.compile(
                r"^(H\d+): the wide adjustment reads n=(\d+) exploration rows \(fewer[^\n]*\)",
                re.M,
            ),
            lambda m: (
                f"{m[1]}: đặc tả rộng dùng n={m[2]} dòng "
                "(ít hơn chính vì thiếu dữ liệu ở các cột thêm)"
            ),
        ),
        (
            re.compile(
                r"^(H\d+): drops the rows where (\w+) = 0 when ([^\n]+?) > 0 \(your 'exclude' "
                r"answer at the data step\): (\d+) of (\d+) exploration rows, so n=(\d+); [^\n]*$",
                re.M,
            ),
            lambda m: (
                f"{m[1]}: Loại các dòng {m[2]} = 0 khi {m[3].replace(' or ', ' hoặc ')} > 0 "
                f"(theo câu trả lời 'loại' ở bước dữ liệu): {m[4]} trên {m[5]} dòng khám phá, "
                f"còn n={m[6]}; nhánh nghi ngờ đọc cả các dòng đó. Muốn đổi cột, hãy gõ "
                f"`cột sàn {m[2]}: G1` hoặc `cột sàn {m[2]}: không` trong ghi chú khóa. Số dòng "
                "của phần xác nhận được hiện sau khi mở niêm phong."
            ),
        ),
    ],
)
