"""derive_variable: the agent says that a hypothesis is tested through a column derived from the
table's own (a rate, a difference, a product, a log or a z-score), with its reason. Code checks the
sources, keeps the choice and builds the design again with the derived column as the exposure; the
program holds the transform that makes it, and the lock question lists the choice as the agent's.
Nothing here says that the derived column is the right reading of the hypothesis: that stays the
reason the agent gave and the researcher's to object to."""

from __future__ import annotations

from typing import Any, Literal

from logos_contract.actions import ActionGroup, ActionType
from logos_contract.handoff_decisions import EXPOSURE_FORM
from logos_engine import Tool
from logos_engine.context import RunContext
from logos_engine.harness import Actor, HarnessTool, current_workspace
from logos_engine.harness.tool_rules import accepted
from pydantic import BaseModel, Field

from logos_experiment_design import derived, ledger, releases
from logos_experiment_design.tools.common import refuse, unknown_hypothesis
from logos_experiment_design.workbench import build, families, state
from logos_experiment_design.workbench.gap_words import say
from logos_experiment_design.workspace import hypothesis_of, mapping

DERIVE_VARIABLE = ActionType(
    name="experiment_design.derive_variable", group=ActionGroup.object_drafting
)

#: The gaps that say a design was not built: a derived exposure that leaves one is refused.
NOT_BUILT = ("design_not_built", "protocol_not_built")


class DeriveArgs(BaseModel):
    hypothesis_id: str
    kind: Literal["ratio", "difference", "product", "log", "zscore", "at_least"] = Field(
        description="How the column is made: ratio (first over second), difference (first minus "
        "second), product, log or zscore of one column, or at_least: 1 where one column is at "
        "or above its at_percent percentile on the exploration rows, else 0 (a top group against "
        "the rest; with floor_percent, against the band from that percentile up to the cut, such "
        "as the top third against the middle third: at_percent 67, floor_percent 33)."
    )
    variables: list[str] = Field(
        description="The numeric columns it reads, in order: two for a ratio, difference or "
        "product, one for log or zscore. One of them is the exposure of the hypothesis."
    )
    into: str = Field(
        description="The name of the new column; it must not be a column of the table."
    )
    reason: str = Field(
        "",
        description="Why the hypothesis is about this derived quantity and not the raw column, in "
        "one plain sentence the researcher reads in the lock question. Never a reason about the "
        "size of an estimate.",
    )
    at_percent: int | None = Field(
        None,
        ge=1,
        le=99,
        description="at_least only: the percentile of the exploration rows the 1s start at.",
    )
    floor_percent: int | None = Field(
        None,
        ge=1,
        le=98,
        description="at_least only, optional: the rows under this percentile are left out, so "
        "the 0s are the band between it and at_percent.",
    )
    remove: bool = Field(
        False, description="True takes the derived column away: the exposure is the raw column."
    )


def _gaps(ws: Any, hid: str) -> list[str]:
    return [
        g["text"]
        for g in state.gaps_of(ws)
        if g["field"] == hid or g["field"].startswith(f"{hid}.")
    ]


def _cuts(ctx: RunContext, ws: Any, args: DeriveArgs) -> dict[str, Any] | str:
    """The cut and the floor of an ``at_least`` column: the percentiles of its source that the
    release of its spread on the exploration rows holds, fixed now so the confirmation rows never
    set them. Empty for another kind; the reason when they cannot be read."""
    percents = (args.at_percent, args.floor_percent)
    if args.kind != derived.AT_LEAST:
        if any(p is not None for p in percents):
            return "at_percent and floor_percent belong to at_least only"
        return {}
    if args.at_percent is None:
        return "at_least needs at_percent: the percentile the 1s start at"
    if args.floor_percent is not None and args.floor_percent >= args.at_percent:
        return "floor_percent is below at_percent"
    source = args.variables[0]
    if failed := releases.release_missing(ctx, ws, [releases.spread_args(ws, source)]):
        return f"the spread of {source} on the exploration rows was not released: {failed}"
    cut = releases.released_quantile(ws, source, args.at_percent)
    floor = (
        releases.released_quantile(ws, source, args.floor_percent)
        if args.floor_percent is not None
        else None
    )
    if cut is None or (args.floor_percent is not None and floor is None):
        return f"the release of {source} shows no percentiles, so no cut can be fixed"
    if floor is not None and floor >= cut:
        return (
            f"{source} has the same value ({cut:g}) at percentiles {args.floor_percent} and "
            f"{args.at_percent}: the band between them is empty; choose percentiles further apart"
        )
    return {
        "cut": cut,
        "at_percent": args.at_percent,
        **({"floor": floor, "floor_percent": args.floor_percent} if floor is not None else {}),
    }


def _put(ws: Any, hid: str, value: dict[str, Any] | None) -> None:
    held = {k: v for k, v in derived.choices_of(ws).items() if k != hid}
    ws.put(derived.KEY, {**held, **({hid: value} if value is not None else {})}, Actor.code)


def _refit(ctx: RunContext, ws: Any, hid: str) -> str | None:
    """The families and the menu of ``hid`` read the derived column's dictionary row, as a number on
    a scale, in place of the raw column's. A family the new menu does not hold is replaced by the
    first of it, as code does when nobody chose; the replaced family is returned."""
    derived.refit(ws, hid)
    events = mapping(ws, state.EVENT_OPTIONS)
    labels = events.get(hid)
    needs_event = any(
        o["family"] in state.NEEDS_EVENT
        for options in (mapping(ws, "measures").get(hid) or {}).values()
        for o in options
    )
    if labels is None and needs_event:
        labels = families.event_options(ctx, ws, hypothesis_id=hid).get(hid)
        if labels:
            ws.put(state.EVENT_OPTIONS, {**events, hid: labels}, Actor.code)
    named = mapping(ws, state.EVENTS)
    if (
        labels
        and hid not in named
        and (event := families.event_choice(ws, hid, labels)) is not None
    ):
        ws.put(state.EVENTS, {**named, hid: event}, Actor.code)
    menus = {**(ws.get(state.MENU) or {}), hid: families.menu(ws, hid)}
    if labels and hid not in (ws.get(state.EVENTS) or {}):
        menus[hid] = [o for o in menus[hid] if o["family"] not in state.NEEDS_EVENT]
    ws.put(state.MENU, menus, Actor.code)
    held = dict(ws.get(state.KEY) or {})
    options = menus[hid]
    if not options or held.get("families", {}).get(hid) in {o["family"] for o in options}:
        return None
    taken = options[0]["family"]
    words = say("family_not_chosen", hid=hid, family=taken)
    ws.put(
        state.KEY,
        {
            **held,
            "families": {**held.get("families", {}), hid: taken},
            "chosen_by": {**held.get("chosen_by", {}), hid: {"by": "code", "words": words}},
        },
        Actor.code,
    )
    return taken


def _derive(ctx: RunContext, args: DeriveArgs) -> dict[str, Any]:
    ws = current_workspace()
    hid = args.hypothesis_id
    if reason := unknown_hypothesis(ws, hid):
        return refuse(reason)
    hypothesis = hypothesis_of(ws, hid)
    assert hypothesis is not None
    before = derived.choice_of(ws, hid)
    if args.remove:
        if before is None:
            return refuse(f"{hid} has no derived column to take away")
        _put(ws, hid, None)
    else:
        reason = args.reason.strip()
        if len(reason) < 20:
            return refuse("reason is due: why the hypothesis is about this derived quantity")
        if found := derived.problems(ws, hid, args.kind, args.variables, args.into.strip()):
            return refuse("; ".join(found))
        cuts = _cuts(ctx, ws, args)
        if isinstance(cuts, str):
            return refuse(cuts)
        who = ledger.decider(ws, EXPOSURE_FORM, hid)
        _put(
            ws,
            hid,
            {
                "kind": args.kind,
                "variables": list(args.variables),
                "into": args.into.strip(),
                "reason": reason,
                **cuts,
                **who,
            },
        )
    held = {
        name: ws.get(name)
        for name in (
            state.KEY,
            state.MENU,
            "families",
            "measures",
            state.EVENT_OPTIONS,
            state.EVENTS,
        )
    }
    held_gaps = state.stored_gaps(ws)
    replaced = _refit(ctx, ws, hid)
    event_gaps = [
        g
        for g in state.stored_gaps(ws)
        if g["kind"] == state.EVENT_NOT_CHOSEN and g["field"] == hid
    ]
    build.rebuild(ctx, ws, hypothesis)
    program = mapping(ws, "programs").get(hid) or {}
    wanted = [args.into.strip()] if not args.remove else hypothesis["exposure"]
    if program.get("exposure") != wanted:
        # a design that does not hold is refused, and the design goes back to before
        unheld = next(
            (g["text"] for g in state.gaps_of(ws) if g["kind"] in NOT_BUILT and g["field"] == hid),
            "the design does not hold with it",
        )
        _put(ws, hid, before)
        for name, value in held.items():
            ws.put(name, value, Actor.code)
        if not ((held[state.KEY] or {}).get("families") or {}).get(hid):
            build.clear(ws, hid)
            ws.put(state.GAPS, held_gaps, Actor.code)
        build.rebuild(ctx, ws, hypothesis)
        for gap in held_gaps:
            if gap["kind"] == state.EVENT_NOT_CHOSEN and gap["field"] == hid:
                state.add_gap(ws, gap["kind"], gap["field"], gap["text"])
        return refuse(unheld)
    if replaced is not None:
        state.add_gap(
            ws, state.FAMILY_NOT_CHOSEN, hid, say("family_not_chosen", hid=hid, family=replaced)
        )
    for gap in event_gaps:
        state.add_gap(ws, gap["kind"], gap["field"], gap["text"])
    ledger.settle_objection(ws, EXPOSURE_FORM, hid)
    return accepted(
        hypothesis_id=hid,
        exposure=program.get("exposure"),
        family=program.get("family"),
        derived=None if args.remove else derived.formula(derived.choice_of(ws, hid) or {}),
        first_answer=(ws.get(state.FIRST_ANSWERS) or {}).get(hid),
        gaps=_gaps(ws, hid),
        note="the estimand, the protocol and the program now name this column as the exposure and "
        "the program makes it from its sources; the lock question lists it with your reason",
    )


def derive_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "derive_variable",
                "Test a hypothesis through a column derived from the table's own, when the "
                "hypothesis is about a quantity the table does not hold as a column (a rate such "
                "as one column per another, a difference, a product, a log or a z-score). Give "
                "its kind, the numeric columns it reads (one of them the hypothesis's exposure), "
                "the new column's name and your reason. The design is built again with the "
                "derived column as the exposure; the lock question lists it as your choice.",
                DeriveArgs,
                _derive,
                mutates=True,
            ),
            DERIVE_VARIABLE.name,
        )
    ]
