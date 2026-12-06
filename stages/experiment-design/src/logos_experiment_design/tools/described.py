"""The adjustment set the review describes against the one the program runs: the researcher
decides, once.

The review states, column by column, whether the main design adjusts for a candidate
(``premises.grounds``). The program adjusts for what the agent's ``set_adjustment`` chose. The two
are read apart, so a plan can describe one design and run another. A column that differs is a
disagreement between two readings of the plan, and the researcher is asked before the lock, once
for each difference. Running the program as it stands keeps the difference as a stated limit;
asking for the described set sends the agent back to ``set_adjustment``, and the set it then
chooses is the record that decides: what still differs is stated at the lock, not asked again."""

from __future__ import annotations

from logos_engine import AskOption
from logos_engine.context import RunContext
from logos_engine.harness import Actor, Ask, QuestionRefused, Workspace

from logos_experiment_design import adjustment, covariates, ledger, lines_words, premises, timing
from logos_experiment_design.tools.common import ask_researcher
from logos_experiment_design.workbench import state
from logos_experiment_design.workspace import hypotheses_of, hypothesis_of, mapping, put

#: The differences the researcher let stand: ``{hypothesis: [column, ...]}``, the columns that
#: differed when they answered.
ANSWERED = "described_answers"
#: The differences the researcher asked to follow, by hypothesis: the columns that differed and the
#: set of the agent at that time, so a set chosen after the answer is told from one chosen before.
FOLLOWED = "described_follow"
RUN, FOLLOW = "run", "follow"


def differences(ws: Workspace, hid: str) -> tuple[list[str], list[str]]:
    """The columns the review says the design adjusts for that the program leaves out, and the
    columns it says the design does not adjust for that the program holds."""
    held = set((mapping(ws, "programs").get(hid) or {}).get("covariates") or [])
    read = premises.grounds(ws, hid)
    missing = sorted(c for c, g in read.items() if g["enters"] and c not in held)
    # a column the researcher approved in the main set stays in it: the review's read of the rows
    # is a premise, not a reason to ask them again about their own decision
    approved = ledger.in_force(ledger.records(ws), ledger.ADJUSTMENT_SET, hid)
    kept = (
        set(approved.value or []) if approved is not None and approved.by == "researcher" else set()
    )
    extra = sorted(c for c, g in read.items() if not g["enters"] and c in held and c not in kept)
    return missing, extra


def words(hid: str, missing: list[str], extra: list[str]) -> str:
    parts = []
    if missing:
        parts.append(
            f"the screen reads {', '.join(missing)} as a common cause; "
            "the program does not adjust for it"
        )
    if extra:
        parts.append(
            f"the screen does not read {', '.join(extra)} as a common cause; "
            "the program adjusts for it"
        )
    return f"{hid}: " + "; ".join(parts)


def _ask(hid: str, missing: list[str], extra: list[str]) -> Ask:
    return Ask(
        header="Adjustment",
        text=(
            f"{words(hid, missing, extra)}. The plan describes one design and runs another. "
            "Run the program as it stands, with the difference stated as a limit, or have the "
            "agent set the adjustment to what the review describes?"
        ),
        options=(
            AskOption(
                id=FOLLOW,
                label="Set the adjustment to what the review describes",
                description="the agent calls set_adjustment again, then the lock is asked",
            ),
            AskOption(
                id=RUN,
                label="Run the program as it stands",
                description="the difference stays a stated limit of the plan",
            ),
        ),
        recommended=FOLLOW,
        why="The plan you lock should describe the design that runs.",
    )


def stuck(ws: Workspace) -> str | None:
    """The refusal of ``refusal`` that needs no question: the researcher asked for the described
    set and the agent has not chosen a set again. Known before the lock is put to them."""
    answered = mapping(ws, ANSWERED)
    for h in hypotheses_of(ws):
        hid = h["id"]
        missing, extra = differences(ws, hid)
        if not (missing or extra) or answered.get(hid) == [*missing, *extra]:
            continue
        asked = mapping(ws, FOLLOWED).get(hid)
        if (
            asked
            and asked["differences"] == [*missing, *extra]
            and mapping(ws, state.ADJUSTMENT).get(hid) == asked["adjustment"]
        ):
            return (
                f"{words(hid, missing, extra)}; the researcher asked for the described set: call "
                f"set_adjustment for {hid} again"
            )
    return None


def refusal(ctx: RunContext, ws: Workspace) -> str | None:
    """Why the plan cannot lock while its described and executed sets differ and the researcher
    has not answered for that difference."""
    answered = mapping(ws, ANSWERED)
    for h in hypotheses_of(ws):
        hid = h["id"]
        missing, extra = differences(ws, hid)
        if not (missing or extra) or answered.get(hid) == [*missing, *extra]:
            continue
        if (asked := mapping(ws, FOLLOWED).get(hid)) and asked["differences"] == [*missing, *extra]:
            # the researcher answered this difference already and is not asked it again: the set
            # the agent chose since (its columns, roles and reasons) is the record that decides,
            # and what still differs from the review is a stated limit of the plan
            if mapping(ws, state.ADJUSTMENT).get(hid) != asked["adjustment"]:
                put(ws, ANSWERED, {**answered, hid: [*missing, *extra]}, Actor.code)
                continue
            return (
                f"{words(hid, missing, extra)}; the researcher asked for the described set: call "
                f"set_adjustment for {hid} again"
            )
        try:
            said = ask_researcher(
                ctx,
                f"described:{hid}:{','.join(missing)}:{','.join(extra)}",
                lambda _w, hid=hid, m=missing, e=extra: _ask(hid, m, e),
            )
        except QuestionRefused:
            said = None
        if said is None or said.by != "researcher":
            return f"{words(hid, missing, extra)}, and the researcher did not decide"
        if said.option_id == RUN:
            put(ws, ANSWERED, {**answered, hid: [*missing, *extra]}, Actor.code)
            continue
        put(
            ws,
            FOLLOWED,
            {
                **mapping(ws, FOLLOWED),
                hid: {
                    "differences": [*missing, *extra],
                    "adjustment": mapping(ws, state.ADJUSTMENT).get(hid),
                },
            },
            Actor.code,
        )
        return (
            f"{words(hid, missing, extra)}; the researcher asks for the described set: call "
            f"set_adjustment for {hid} again"
        )
    return None


def reference_lines(ws: Workspace, hid: str) -> list[str]:
    """The columns the reference comparison (every column the timeline places before the exposure)
    adds to the main set or leaves out of it, each with the role and the reason the agent gave
    it."""
    hypothesis = hypothesis_of(ws, hid)
    program = mapping(ws, "programs").get(hid)
    if hypothesis is None or program is None:
        return []
    main = list(program.get("covariates") or [])
    pre = covariates.candidates_of(ws, hypothesis)
    roles = (mapping(ws, state.ADJUSTMENT).get(hid) or {}).get("roles") or {}
    name = adjustment.PRE_EXPOSURE
    found = []
    for column in (c for c in pre if c not in main):
        said = roles.get(column)
        lang = ws.ctx.language
        why = (
            lines_words.reason(f"{said['role']}: {said['reason']}", lang)
            if said
            else lines_words.line("no_role", lang)
        )
        found.append(
            lines_words.line("comparison_adds", lang, hid=hid, name=name, column=column, why=why)
        )
    found += [
        lines_words.line("comparison_drops", ws.ctx.language, hid=hid, name=name, column=column)
        for column in main
        if column not in pre
    ]
    return found


def lines(ws: Workspace) -> list[str]:
    """What the lock question states about the two sets: each difference, and the reason of the
    agent for leaving out a column the researcher placed before the exposure."""
    out = []
    for h in hypotheses_of(ws):
        hid = h["id"]
        out += reference_lines(ws, hid)
        missing, extra = differences(ws, hid)
        if missing or extra:
            choice = (mapping(ws, state.ADJUSTMENT).get(hid)) or {}
            if not mapping(ws, ANSWERED).get(hid):
                kept = ""
            elif mapping(ws, FOLLOWED).get(hid):
                kept = (
                    " (you asked for the described set; the agent's set stands on its reason: "
                    f"{str(choice.get('reason') or '').strip()})"
                )
            else:
                kept = " (you let it stand)"
            out.append(f"{words(hid, missing, extra)}{kept}")
        choice = (mapping(ws, state.ADJUSTMENT).get(hid)) or {}
        if choice.get("by") != "researcher" and (why := str(choice.get("reason") or "").strip()):
            out += [
                f"{hid}: {c} was placed before the exposure by you; the agent left it out: {why}"
                for c, word in timing.words_of(ws, hid).items()
                if word == timing.BEFORE
                and c not in (choice.get("covariates") or [])
                and not timing.held_in_plan(ws, hid, c)
            ]
    return out
