"""A column an adjustment set holds that a mediator is said to be: the researcher decides, once.

The hypothesis stage may propose that the exposure acts on the outcome through a column (a
mediator rival), or the researcher may call a column a step between the two. A set that adjusts
for such a column holds that path fixed. The table cannot settle which it is, so the researcher
is asked, with what the data says of the column's order beside the question. Their answer is
their record: keeping the column needs their reason, removing it takes it out of the set. It is
asked once, and the mediator rival stays a stated limit either way."""

from __future__ import annotations

from logos_engine import AskOption
from logos_engine.answering import under_answer
from logos_engine.context import OTHER_OPTION, RunContext
from logos_engine.harness import Ask, QuestionRefused, Workspace

from logos_experiment_design import ledger
from logos_experiment_design.tools.common import ask_researcher
from logos_experiment_design.workspace import hypothesis_of

KEEP, REMOVE = "keep", "remove"


def facts(ws: Workspace, hid: str, column: str) -> list[str]:
    """What the dataset stage recorded that bears on when ``column`` was fixed against the
    exposure of ``hid``: one cross-section, a timeline that holds it as concurrent."""
    return ledger.order_facts(ws, column)


def _ask(ws: Workspace, hid: str, column: str) -> Ask:
    hypothesis = hypothesis_of(ws, hid) or {}
    exposure, outcome = ", ".join(hypothesis["exposure"]), ", ".join(hypothesis["outcome"])
    source = ledger.mediated_sources(ws, hid)[column]
    role = ledger.bad_role(ws, hid, column)
    called = {
        "mediator": f"a step between {exposure} and {outcome}",
        "collider": f"changed by both {exposure} and {outcome}",
    }
    held_fixed = (
        "that path fixed and hide part of the effect"
        if role != "collider"
        else "a path between them open that is not a cause"
    )
    said = (
        f"You called {column} {called[role or 'mediator']}"
        if source == "researcher"
        else f"The hypothesis stage proposed that {exposure} acts on {outcome} through {column}, "
        "and the table cannot tell that apart without a confirmed time order"
    )
    seen = facts(ws, hid, column)
    detail = ["What the data records say of its order:", *[f"- {f}" for f in seen]] if seen else []
    recommended = REMOVE if source == "researcher" or seen else KEEP
    return Ask(
        header="Adjustment",
        text="\n".join(
            [
                f"{hid}: the plan adjusts for {column}. {said}; adjusting for it would hold "
                f"{held_fixed}.",
                *detail,
                f"Keep adjusting for {column}, or remove it from the set? Your own records of "
                "the column are not changed by this answer.",
            ]
        ),
        # the recommended option stands first
        options=tuple(
            sorted(
                (
                    AskOption(
                        id=KEEP,
                        label=f"Keep adjusting for {column}: choose Other and type why",
                        description="your typed reason is recorded as yours; the mediator rival "
                        "stays a stated limit of the plan",
                    ),
                    AskOption(
                        id=REMOVE,
                        label=f"Remove {column} from the set",
                        description="the plan states it as left out at your choice; the rival "
                        "stays a stated limit",
                    ),
                ),
                key=lambda o: o.id != recommended,
            )
        ),
        recommended=recommended,
        why="Only you can decide whether the column came before the exposure or after it.",
    )


def _decide(ctx: RunContext, ws: Workspace, hid: str, column: str) -> str | None:
    try:
        said = ask_researcher(ctx, f"mediated:{hid}:{column}", lambda _: _ask(ws, hid, column))
    except QuestionRefused:
        return None
    if said.by != "researcher":
        return None
    typed = said.text.strip()
    ref = said.ref(f"mediated:{hid}:{column}")
    if said.option_id == REMOVE:
        with under_answer(ref):
            ledger.answer_mediated(
                ws, hid, column, ledger.LEFT_OUT, typed or f"removed {column}: it may be a mediator"
            )
        return REMOVE
    if said.option_id in (KEEP, OTHER_OPTION.id) and typed:
        with under_answer(ref):
            ledger.answer_mediated(ws, hid, column, ledger.KEPT_ADJUSTING, typed)
        return KEEP
    return None


def settle(
    ctx: RunContext, ws: Workspace, hid: str, columns: list[str]
) -> tuple[list[str], str | None]:
    """``columns`` without those the researcher removed from the set of ``hid``, and the reason
    nothing can go on when a mediated column of it is still undecided: each is asked once."""
    kept = []
    for column in columns:
        if column in ledger.mediated_columns(ws, hid):
            held = ledger.mediated_answer(ws, hid, column)
            if held is None and _decide(ctx, ws, hid, column) is None:
                return columns, (
                    f"the set adjusts for {column}, which is said to be a step between the "
                    "exposure and the outcome, and the researcher did not decide: they keep it "
                    "with a reason or remove it. Leave it out of the set, or ask again"
                )
            held = ledger.mediated_answer(ws, hid, column)
            if held is not None and held.value == ledger.LEFT_OUT:
                continue
        kept.append(column)
    return kept, None
