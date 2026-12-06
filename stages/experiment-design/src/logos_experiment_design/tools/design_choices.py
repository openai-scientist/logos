"""set_population, set_negative_control and set_fork. The agent states one part of the design
and its reason; code fills the rest, checks it, keeps the choice and applies it again on every
rebuild (``workbench.choices``). The lock question shows each choice with its reason."""

from __future__ import annotations

from typing import Any, Literal

from logos_analysis import rival_contrast
from logos_contract.actions import ActionGroup, ActionType
from logos_contract.artifacts import AnalysisFamily, RowFilter
from logos_contract.handoff_decisions import FORK, RIVAL_JUDGEMENT, ROWS_KEPT, rival_subject
from logos_engine import Tool
from logos_engine.context import RunContext
from logos_engine.harness import Actor, HarnessTool, current_workspace
from logos_engine.harness.tool_rules import accepted, describe, observation, violations
from pydantic import BaseModel, Field

from logos_experiment_design import adjustment, ledger, releases, rival_tests
from logos_experiment_design.plan import main_program
from logos_experiment_design.tools.common import refuse
from logos_experiment_design.tools.workbench_rules import (
    CONTROL_RULES,
    FORK_RULES,
    POPULATION_RULES,
    call_of,
)
from logos_experiment_design.workbench import build, choices, state
from logos_experiment_design.workspace import (
    hypothesis_of,
    mapping,
    population_rows,
    variables_of,
)

SET_POPULATION = ActionType(
    name="experiment_design.set_population", group=ActionGroup.object_drafting
)
SET_NEGATIVE_CONTROL = ActionType(
    name="experiment_design.set_negative_control", group=ActionGroup.object_drafting
)
SET_FORK = ActionType(name="experiment_design.set_fork", group=ActionGroup.object_drafting)
SET_FORKS = ActionType(name="experiment_design.set_forks", group=ActionGroup.object_drafting)

_REASON = (
    "in one plain sentence the researcher reads in the lock question. Never a reason about the "
    "size of an estimate."
)


def _gaps(ws: Any, hid: str) -> list[str]:
    return [
        g["text"]
        for g in state.gaps_of(ws)
        if g["field"] == hid or g["field"].startswith(f"{hid}.")
    ]


def _not_applied(ws: Any, field: str) -> str | None:
    return next(
        (
            g["text"]
            for g in state.gaps_of(ws)
            if g["kind"] == state.CHOICE_NOT_APPLIED and g["field"] == field
        ),
        None,
    )


def _put(ws: Any, key: str, hid: str, value: Any) -> None:
    held = {k: v for k, v in (ws.get(key) or {}).items() if k != hid}
    ws.put(key, {**held, **({hid: value} if value is not None else {})}, Actor.code)


class PopulationArgs(BaseModel):
    hypothesis_id: str
    column: str = Field(
        "",
        description="The column that says who the question is about, usually the one a gap or "
        "the question map names for the population.",
    )
    levels: list[str] = Field(
        default_factory=list,
        description="The levels kept, spelled as show_levels lists them; empty for a range.",
    )
    min: float | None = Field(None, description="The lowest value kept, for a numeric range.")
    max: float | None = Field(None, description="The highest value kept, for a numeric range.")
    reason: str = Field(
        min_length=20,
        description="Why these rows are the people the question names, " + _REASON,
    )
    remove: bool = Field(
        False, description="True takes the agent's rows away: the design reads every row again."
    )


def _population(ctx: RunContext, args: PopulationArgs) -> dict[str, Any]:
    ws = current_workspace()
    hid = args.hypothesis_id
    before = (ws.get(state.POPULATION) or {}).get(hid)
    if args.remove:
        if found := violations(POPULATION_RULES[:3], call_of(ws, args)):
            return observation(found)
        _put(ws, state.POPULATION, hid, None)
    else:
        if args.levels and args.column in variables_of(ws):
            # the labels of the column over the rows before the lock: no outcome is read
            releases.release_missing(ctx, ws, [releases.levels_args(ws, args.column)])
        if found := violations(POPULATION_RULES, call_of(ws, args)):
            return observation(found)
        kept = list(dict.fromkeys(args.levels))
        # held as the program holds a filter, so the two compare equal
        rows = RowFilter(
            variable=args.column,
            levels=kept,
            min=None if kept else args.min,
            max=None if kept else args.max,
        ).model_dump(mode="json")
        who = ledger.decider(ws, ROWS_KEPT, hid)
        _put(ws, state.POPULATION, hid, {"filter": rows, "reason": args.reason.strip(), **who})
    hypothesis = hypothesis_of(ws, hid)
    assert hypothesis is not None
    build.rebuild(ctx, ws, hypothesis)
    if not args.remove and (unheld := _not_applied(ws, f"{hid}.population")):
        # rows that do not make a valid design are refused, and the design goes back to before
        _put(ws, state.POPULATION, hid, before)
        build.rebuild(ctx, ws, hypothesis)
        return refuse(unheld)
    ledger.settle_objection(ws, ROWS_KEPT, hid)
    return accepted(
        hypothesis_id=hid,
        population=(mapping(ws, "programs").get(hid) or {}).get("population"),
        rows=population_rows(ws, hid),
        first_answer=(ws.get(state.FIRST_ANSWERS) or {}).get(hid),
        gaps=_gaps(ws, hid),
        note="every computation of this design reads these rows, up to the confirmation run and "
        "its second path; the lock question states them with your reason, and the researcher "
        "can decline and say what to change",
    )


class ControlArgs(BaseModel):
    hypothesis_id: str
    column: str | None = Field(
        None,
        description="A column the exposure should not change; none when you judge that no "
        "column can be one.",
    )
    reason: str = Field(
        min_length=20,
        description="The mechanism: why the exposure should show no relation to the column, or "
        "why no column can be a control, " + _REASON,
    )


def _control(ctx: RunContext, args: ControlArgs) -> dict[str, Any]:
    ws = current_workspace()
    hid = args.hypothesis_id
    if found := violations(CONTROL_RULES, call_of(ws, args)):
        return observation(found)
    reason = args.reason.strip()
    chosen = {"variable": args.column, "reason": reason} if args.column else {"none_reason": reason}
    _put(ws, state.CONTROL, hid, chosen)
    ledger.settle_objection(ws, ledger.NEGATIVE_CONTROL, hid)
    choices.apply_robustness(ws, hid)
    return accepted(
        hypothesis_id=hid,
        negative_control=(mapping(ws, "robustness").get(hid) or {}).get("negative_control"),
        gaps=_gaps(ws, hid),
        note="the execution stage runs the design of the plan with this column as its outcome, "
        "on the same rows; a relation there warns that the main result may be bias",
    )


class RegionArgs(BaseModel):
    expected: float = Field(description="The estimate this explanation expects the design to give.")
    low: float | None = Field(None, description="Lower end of the region it favours; none is open.")
    high: float | None = Field(
        None, description="Upper end of the region it favours; none is open."
    )


class ContrastArgs(BaseModel):
    quantity: Literal["estimate"] = "estimate"
    unit: str = Field(description="The unit of the estimate, as the outcome is measured.")
    rows: Literal["exploration", "confirmation"] = "confirmation"
    hypothesis: RegionArgs
    rival: RegionArgs


class ForkArgs(BaseModel):
    hypothesis_id: str
    name: str = Field(
        "",
        max_length=40,
        description="A short name of the design. Left out only to say that no design can tell a "
        "rival from the hypothesis (rival with no_test_reason).",
    )
    change: str = Field(
        "", description="What the design changes against the design of the plan, in words."
    )
    family: str | None = Field(None, description="Another registry family, when it changes it.")
    covariates: list[str] | None = Field(
        None, description="The columns it adjusts for, when it changes them (empty for none)."
    )
    population: list[RowFilter] | None = Field(
        None,
        description="The row filters it uses beside the groups of the exposure the plan "
        "compares, when it changes them (empty for every row).",
    )
    reason: str = Field("", description="What this comparison tells the researcher, " + _REASON)
    purpose: Literal["reported_only", "adjustment_comparison", "robustness_check"] | None = Field(
        None,
        description="What the design is for, sealed with the plan: adjustment_comparison (another "
        "set of columns: a different answer says the result depends on the set), "
        "robustness_check (another family or rows: a different answer says the result is "
        "fragile) or reported_only (shown, never bears on the claim). Left out, code states the "
        "purpose from what the design changes and records it as code's.",
    )
    rival: str = Field(
        "",
        description="The words of a rival explanation of this hypothesis, as the hypothesis lists "
        "them, when this design is the test that tells it from the hypothesis. Then say what each "
        "explanation predicts the design will show.",
    )
    predicts: str = Field(
        "",
        description="What this design is expected to show if the main answer is sound, and what "
        "a different answer would mean for the question, in one or two plain sentences. Not "
        "required, but a design with no stated expectation reads as a fishing comparison.",
    )
    predicts_hypothesis: str = Field(
        "", description="With rival: what the hypothesis predicts this design will show."
    )
    predicts_rival: str = Field(
        "", description="With rival: what the rival predicts this design will show instead."
    )
    contrast: ContrastArgs | None = Field(
        None,
        description="With rival: the results that favour each explanation, as numbers: the "
        "region of the estimate of this design that favours the hypothesis and the region that "
        "favours the rival (the two must not overlap; a result between them reads unresolved), "
        "each with the estimate it expects. A result is read in a region only when its whole "
        "interval lies in it, so a region narrower than the interval reads nothing; "
        "rows=exploration is shown at the lock and is not read after the unseal. Code shows how "
        "often each world would land in each region at the rows of the design; "
        "the researcher reads that in the lock question.",
    )
    no_test_reason: str = Field(
        "",
        description="With rival and no name: why this table cannot tell the rival from the "
        "hypothesis, in one plain sentence the researcher reads in the lock question.",
    )
    remove: bool = Field(
        False,
        description="True removes the design of this name; with rival and no name, the reason "
        "that no design can tell the rival.",
    )


def _judge_rival(ws: Any, hid: str, words: str, value: dict[str, Any], reason: str) -> None:
    """Record the agent's judgement of how a rival is told from its hypothesis, so a later try of
    the stage reads it in the research ledger."""
    ledger.write(
        ws,
        kind=RIVAL_JUDGEMENT,
        subject=rival_subject(hid, words),
        value=value,
        by="agent",
        reason=reason.strip(),
    )


def _record_fork(ws: Any, hid: str, name: str, value: dict[str, Any], reason: str) -> None:
    """Record the agent's fork (or its removal) in the stage's records, for the same reason."""
    # the researcher's when they approved the call or objected to this fork by its id, with their
    # words as the reason
    who = ledger.decider(ws, FORK, f"{hid}:{name}")
    ledger.write(
        ws,
        kind=FORK,
        subject=f"{hid}:{name}",
        value=value,
        by=who["by"],
        reason=(who["words"] or reason).strip(),
        evidence_refs=who["refs"],
    )
    ledger.settle_objection(ws, FORK, f"{hid}:{name}")


def _rival_untested(ws: Any, args: ForkArgs) -> dict[str, Any]:
    """Record, or take away, the agent's reason that no design tells a rival from its hypothesis."""
    hid = args.hypothesis_id
    words = rival_tests.find(ws, hid, args.rival)
    if words is None:
        return refuse(_unknown_rival(ws, hid))
    held = rival_tests.untested(ws, hid)
    if args.remove:
        if held.pop(rival_tests.key_of(words), None) is not None:
            _judge_rival(ws, hid, words, {"removed": True}, args.no_test_reason)
    else:
        if len(args.no_test_reason.strip()) < 20:
            return refuse("give the reason in a plain sentence")
        held[rival_tests.key_of(words)] = {
            "statement": words,
            "reason": args.no_test_reason.strip(),
        }
        _judge_rival(
            ws,
            hid,
            words,
            {"statement": words, "test": {"none": args.no_test_reason.strip()}},
            args.no_test_reason,
        )
    _put(ws, rival_tests.UNTESTED, hid, held or None)
    return accepted(
        hypothesis_id=hid,
        rival=words,
        note="the plan carries the reason that the table cannot tell this rival from the "
        "hypothesis, and the lock question lists it",
    )


def _unknown_rival(ws: Any, hid: str) -> str:
    named = rival_tests.statements(ws, hid)
    return (
        f"{hid} has no rival with those words; its rivals are: " + " | ".join(named)
        if named
        else f"{hid} has no rival explanation"
    )


def _rival_design(ws: Any, args: ForkArgs) -> tuple[dict[str, Any] | None, str | None]:
    """The part of a fork choice that says which rival it tells from the hypothesis and what each
    explanation predicts, or the reason it cannot be made."""
    if not args.rival:
        return None, None
    hid = args.hypothesis_id
    words = rival_tests.find(ws, hid, args.rival)
    if words is None:
        return None, _unknown_rival(ws, hid)
    if len(args.predicts_hypothesis.strip()) < 20 or len(args.predicts_rival.strip()) < 20:
        return None, "say what the hypothesis and what the rival each predict, in plain sentences"
    return {
        "statement": words,
        "predicts_hypothesis": args.predicts_hypothesis.strip(),
        "predicts_rival": args.predicts_rival.strip(),
    }, None


def _fork(ctx: RunContext, args: ForkArgs) -> dict[str, Any]:
    ws = current_workspace()
    hid = args.hypothesis_id
    if found := violations(FORK_RULES, call_of(ws, args)):
        return observation(found)
    if args.rival and not args.name:
        return _rival_untested(ws, args)
    if not args.name:
        return refuse("name the design")
    held = choices.fork_choices(ws, hid)
    if args.remove:
        if (gone := held.pop(args.name, None)) is not None:
            _record_fork(ws, hid, args.name, {"removed": True}, args.reason)
            if said := (gone.get("rival") or {}).get("statement"):
                _judge_rival(ws, hid, said, {"removed": True}, args.reason)
    else:
        overrides: dict[str, Any] = {}
        if args.family is not None:
            if args.family not in {f.value for f in AnalysisFamily}:
                return refuse(f"{args.family} is not a registry family")
            overrides["family"] = args.family
        if args.covariates is not None:
            overrides["covariates"] = list(dict.fromkeys(args.covariates))
        if args.population is not None:
            overrides["population"] = [f.model_dump(mode="json") for f in args.population]
            named = [f["variable"] for f in overrides["population"] if f.get("levels")]
            known = [n for n in dict.fromkeys(named) if n in variables_of(ws)]
            if known:
                releases.release_missing(ctx, ws, [releases.levels_args(ws, n) for n in known])
        if not overrides:
            return refuse("say what the design changes: a family, the covariates or the rows")
        if len(args.change.strip()) < 10 or len(args.reason.strip()) < 20:
            return refuse("give the change in words and the reason, each in a plain sentence")
        index = sorted([*held, args.name]).index(args.name) + 1
        row = choices.fork_row(ws, hid, index, overrides)
        if why := choices.fork_problem(ws, hid, args.name, row):
            return refuse(why)
        tells, why = _rival_design(ws, args)
        if why:
            return refuse(why)
        asked = args.contrast.model_dump(mode="json") if tells and args.contrast else None
        if asked and (why := rival_contrast.problem(asked)):
            return refuse(why)
        if asked:
            # its forecast follows the rows of the plan (``build.refresh_forecasts``)
            tells = {**tells, "contrast": asked}
        purpose = adjustment.RIVAL_TEST if tells else args.purpose
        held[args.name] = {
            "change": args.change.strip(),
            "reason": args.reason.strip(),
            "overrides": overrides,
            **({"predicts": args.predicts.strip()} if args.predicts.strip() else {}),
            **({"rival": tells} if tells else {}),
            **({"purpose": purpose} if purpose else {}),
        }
        _record_fork(
            ws,
            hid,
            args.name,
            {
                "name": args.name,
                "change": args.change.strip(),
                "overrides": overrides,
                **({"predicts": args.predicts.strip()} if args.predicts.strip() else {}),
                **({"rival": tells["statement"]} if tells else {}),
            },
            args.reason,
        )
        if tells:
            _judge_rival(
                ws,
                hid,
                tells["statement"],
                {"statement": tells["statement"], "test": {"fork": args.name}},
                args.reason,
            )
            untested = rival_tests.untested(ws, hid)
            if untested.pop(rival_tests.key_of(tells["statement"]), None) is not None:
                _put(ws, rival_tests.UNTESTED, hid, untested or None)
    _put(ws, state.FORKS, hid, held or None)
    choices.apply_robustness(ws, hid)
    build.refresh_cohort_diagnosis(ctx, ws, hid)
    main = main_program(ws, hid)
    changed = (
        {
            "purpose_set_by_code": f"you gave {args.purpose}; a design that tells a rival from the "
            f"hypothesis is sealed as {adjustment.RIVAL_TEST}"
        }
        if not args.remove and args.rival and args.purpose not in (None, adjustment.RIVAL_TEST)
        else {}
    )
    return accepted(
        hypothesis_id=hid,
        **changed,
        forks=[f["name"] for f in (mapping(ws, "robustness").get(hid) or {}).get("forks") or []],
        main_complete_on=main.complete_on if main is not None else [],
        gaps=_gaps(ws, hid),
        note="the lock question lists the comparison and your reason. The main fit also "
        "requires observed values for columns in main_complete_on to compare on shared rows",
    )


class ForksArgs(BaseModel):
    forks: list[ForkArgs] = Field(
        min_length=1,
        description="Every design to add, change or remove, each with its own hypothesis_id and "
        "the fields set_fork takes, across one or several hypotheses.",
    )


def _forks(ctx: RunContext, args: ForksArgs) -> dict[str, Any]:
    """Each fork as ``_fork`` takes it, in order, with a result of its own: a fork that is
    refused changes nothing and leaves the others in the batch."""
    results = []
    for item in args.forks:
        done = _fork(ctx, item)
        results.append({"hypothesis_id": item.hypothesis_id, "name": item.name, **done})
    return accepted(
        results=results,
        applied=[r["name"] or r["hypothesis_id"] for r in results if "error" not in r],
        not_applied=[r["name"] or r["hypothesis_id"] for r in results if "error" in r],
    )


def design_choice_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "set_population",
                describe(
                    "Set, before the lock, the rows one hypothesis is tested on: the people the "
                    "question names, as levels of a column (read them with show_levels) or a "
                    "numeric range. Code builds the design again on those rows, and keeps them "
                    "through every later rebuild; the lock question states them, the rows kept "
                    "and left out, and your reason. remove takes them away. Never choose rows by "
                    "an estimate.",
                    POPULATION_RULES,
                ),
                PopulationArgs,
                _population,
                memo=False,
                mutates=True,
            ),
            SET_POPULATION.name,
        ),
        HarnessTool(
            Tool(
                "set_negative_control",
                describe(
                    "Choose, before the lock, a negative control of one hypothesis: a column the "
                    "exposure should not change. The execution stage runs the design of the plan "
                    "with it as the outcome, on the same rows; a relation there warns of bias. "
                    "Send no column, with the reason, when you judge none can be one. Code checks "
                    "the column and keeps the choice through every rebuild.",
                    CONTROL_RULES,
                ),
                ControlArgs,
                _control,
                memo=False,
                mutates=True,
            ),
            SET_NEGATIVE_CONTROL.name,
        ),
        HarnessTool(
            Tool(
                "set_fork",
                describe(
                    "Add, change or remove, before the lock, a comparison design of your own for "
                    "one hypothesis: the design of the plan with another family, other "
                    "covariates or other rows. It runs beside the design of the plan and never "
                    "changes its test. Code builds its program from the plan's, checks it, and "
                    "keeps it through every rebuild; a fork that "
                    "no longer holds stays recorded and a gap says why. The same call can make "
                    "the design the test of a rival explanation (rival, with what the hypothesis "
                    "and the rival each predict it will show): it is locked with the plan, run "
                    "with the other programs and read beside the rival it answers. When no "
                    "design of this table can tell a rival from the hypothesis, say so with "
                    "rival and no_test_reason and no name.",
                    FORK_RULES,
                ),
                ForkArgs,
                _fork,
                memo=False,
                mutates=True,
            ),
            SET_FORK.name,
        ),
        HarnessTool(
            Tool(
                "set_forks",
                (
                    "set_fork for several designs in one call, across one or several hypotheses: "
                    "each entry takes the arguments of set_fork and gets a result of its own, so "
                    "a design that is refused changes nothing and leaves the others. Prefer it "
                    "when you plan more than one design. The designs code lists are suggestions; "
                    "yours are not limited to them."
                ),
                ForksArgs,
                _forks,
                memo=False,
                mutates=True,
            ),
            SET_FORKS.name,
        ),
    ]
