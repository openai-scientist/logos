"""The researcher's checkpoints from the writing frame to the draft: the writing frame (key "F"),
shown before the argument is built; the argument plan, shown at the lock; the join of the frame
and the argument ("J"); the story; the sections; the paragraphs; the sentences and words; and each
written section (keys "P1" to "P5", then "S:<section_id>"). Each shows what was built, a
scorecard of the rules it was checked by, and up to three ways to take it; the researcher keeps
it, picks another, or sends a note.

A checkpoint is approved only when no hard rule fails and every checkpoint before it is
approved; a plan checkpoint the researcher keeps with a hard rule failing is approved as their
choice, with the rules recorded. Code alone scores and ranks: a model never grades what it
wrote. In auto mode the system takes the recommended way and says so; a checkpoint whose hard
rules fail is never taken for the researcher, and the run stops there.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import hashlib
import json
from collections.abc import Callable
from typing import Any, Literal

from logos_contract import InteractionMode
from logos_engine import AskLimitReached, AskOption, RunContext, StepError
from pydantic import BaseModel, Field

from logos_writing import gate_words
from logos_writing.feedback import Feedback

#: The checkpoints in the order the paper is built; a section's is "S:<section_id>". The writing
#: frame (F) is built beside the argument, before it; the join (J) after the argument is locked.
ORDER = ["F", "P1", "J", "P2", "P3", "P4", "P5"]
TITLES = {
    "F": "the writing frame",
    "P1": "the argument plan",
    "J": "the frame and the argument",
    "P2": "the story",
    "P3": "the sections",
    "P4": "the paragraphs",
    "P5": "the sentences and words",
}
#: Where the state of every checkpoint is kept between steps.
STATE = "gate_state"
GATE_STATE = "GateState.json"
SCORECARD_SCHEMA = "writing.scorecard/v1"
OPTIONS_SCHEMA = "writing.options/v1"
#: The most ways a checkpoint shows besides the one already built.
MAX_OPTIONS = 3
#: Rounds a note may send a checkpoint back for.
NOTE_ROUNDS = 2
#: Times the researcher's own edits are applied and shown again at one checkpoint.
EDIT_ROUNDS = 1
#: Who decided a checkpoint the light-mode policy approved, and the policy's name.
POLICY_BY = "policy"
POLICY = "light_mechanical"

Status = Literal["pending", "evaluated_fail", "evaluated_pass", "approved", "reopened"]


class Row(BaseModel):
    rule: str
    book_ref: str = ""
    kind: Literal["H", "M"]
    passed: bool
    measure: float | None = None
    threshold: float | None = None
    locator: str = ""
    note: str = ""


class Scorecard(BaseModel):
    """How far a checkpoint's artifact keeps its rules: never how good its content is."""

    checkpoint: str
    rows: list[Row] = Field(default_factory=list)

    @property
    def h_failed(self) -> int:
        return sum(r.kind == "H" and not r.passed for r in self.rows)

    @property
    def m_score(self) -> float:
        m = [r for r in self.rows if r.kind == "M"]
        return round(100 * sum(r.passed for r in m) / len(m), 1) if m else 100.0

    def as_json(self) -> dict[str, Any]:
        return {
            **self.model_dump(mode="json"),
            "h_failed": self.h_failed,
            "m_score": self.m_score,
        }

    def verdict(self) -> str:
        """The scorecard in one clause, for a question whose sheet shows the rows themselves."""
        if self.h_failed:
            failing = (r.rule for r in self.rows if r.kind == "H" and not r.passed)
            rules = ", ".join(dict.fromkeys(failing))
            return f"{_count(self.h_failed, 'hard rule')} still failing ({rules})"
        notes = sum(r.kind == "M" and not r.passed for r in self.rows)
        looks = f", with {_count(notes, 'point')} to look at" if notes else ""
        return f"every hard rule passes{looks}"

    def summary(self) -> str:
        failed = [r for r in self.rows if not r.passed]
        if not failed:
            return "every rule passes"
        # The hard rules first: they are what stops a checkpoint.
        failed.sort(key=lambda r: r.kind != "H")
        return "; ".join(
            f"{'hard' if r.kind == 'H' else 'to look at'}: {r.rule}"
            + (f" ({r.locator})" if r.locator else "")
            + (f" — {r.note}" if r.note else "")
            for r in failed[:6]
        )


def _inline(label: str) -> str:
    """A label inside a sentence: its first word lowered, unless it is an acronym or a name."""
    return label[:1].lower() + label[1:] if label[1:2].islower() else label


def _count(n: int, noun: str) -> str:
    return f"{n} {noun}{'' if n == 1 else 's'}"


def rows_from(
    problems: list[str], rule: str, kind: Literal["H", "M"], book_ref: str = ""
) -> list[Row]:
    """One row for a rule: passed when it found nothing, else one row per problem."""
    if not problems:
        return [Row(rule=rule, kind=kind, passed=True, book_ref=book_ref)]
    out = []
    for p in problems:
        where, _, why = p.partition(": ")
        located = bool(why) and " " not in where.strip()
        out.append(
            Row(
                rule=rule,
                kind=kind,
                passed=False,
                book_ref=book_ref,
                locator=where if located else "",
                note=why if located else p,
            )
        )
    return out


class Option(BaseModel):
    """One way to take a checkpoint: the one built, or another made by a different strategy."""

    option_id: str
    label: str
    strategy: str
    scorecard: Scorecard
    changed: list[str] = Field(default_factory=list)  # what it changes, by locator
    dropped: int = 0  # sentences the verifier dropped from it
    kept: float = 1.0  # share of the built version's words it keeps

    def as_json(self) -> dict[str, Any]:
        return {
            **self.model_dump(mode="json", exclude={"scorecard"}),
            "scorecard": self.scorecard.as_json(),
        }


def rank(options: list[Option]) -> list[Option]:
    """Code's order: no hard rule failing, then fewer sentences dropped, then more of the other
    rules kept, then the fewest changes to what was built."""
    return sorted(
        options,
        key=lambda o: (o.scorecard.h_failed, o.dropped, -o.scorecard.m_score, -o.kept),
    )


class Decision(BaseModel):
    checkpoint: str
    option_id: str  # the way taken; "note" when the researcher sent a note
    approved: bool
    by: Literal["researcher", "agent", "policy"]
    note: str = ""
    #: The researcher's own changes to what was shown (``option_id="edit"``): edits to the plan,
    #: or a choice of option for each paragraph.
    params: dict[str, Any] = Field(default_factory=dict)
    #: The scorecard of the way taken; of the built version when nothing was taken (a note, a
    #: rebuild or an edit still to be shown).
    scorecard: dict[str, Any] = Field(default_factory=dict)
    options: list[dict[str, Any]] = Field(default_factory=list)  # what was shown, ranked
    #: The ways built but not shown: a hard rule of each fails.
    withheld: list[dict[str, Any]] = Field(default_factory=list)


def _now() -> str:
    return dt.datetime.now(dt.UTC).isoformat(timespec="seconds")


def _order_of(key: str) -> int:
    return ORDER.index(key) if key in ORDER else len(ORDER)


def digest(body: Any) -> str:
    raw = body if isinstance(body, bytes | str) else json.dumps(body, sort_keys=True)
    return hashlib.sha256(raw.encode() if isinstance(raw, str) else raw).hexdigest()


def load_state(ctx: RunContext, feedback: Feedback) -> dict[str, dict[str, Any]]:
    return feedback.load(ctx, STATE) or {}


def _ledger(ctx: RunContext, feedback: Feedback, entry: dict[str, Any]) -> None:
    feedback.save(ctx, "approvals", (feedback.load(ctx, "approvals") or []) + [entry])


def evaluated(
    ctx: RunContext,
    feedback: Feedback,
    key: str,
    card: Scorecard,
    checksum: str,
) -> dict[str, dict[str, Any]]:
    """Record that a checkpoint was built and scored. Built again after it was approved, it and
    every checkpoint after it lose their approval, and the ledger says which."""
    state = load_state(ctx, feedback)
    before = state.get(key, {})
    if before.get("status") == "approved":
        cancelled = [
            k
            for k, v in state.items()
            if v.get("status") == "approved" and _order_of(k) >= _order_of(key)
        ]
        for k in cancelled:
            state[k] = {**state[k], "status": "reopened"}
        _ledger(
            ctx,
            feedback,
            {"gate": key, "action": "reopen", "cancelled": cancelled, "at": _now()},
        )
        ctx.emit(
            "writing.gate_reopened",
            {"checkpoint": key, "cancelled": cancelled},
            summary=f"{key} built again: {', '.join(cancelled)} must be approved again",
        )
    state[key] = {
        "status": "evaluated_fail" if card.h_failed else "evaluated_pass",
        "version": before.get("version", 0) + 1,
        "checksum": checksum,
        "h_failed": card.h_failed,
        "m_score": card.m_score,
        "at": _now(),
    }
    feedback.save(ctx, STATE, state)
    ctx.emit(
        "writing.gate_evaluated",
        {"checkpoint": key, "status": state[key]["status"], "scorecard": card.as_json()},
        summary=f"{key} ({TITLES.get(key, key)}): {card.summary()}",
    )
    return state


def checkpoint(
    ctx: RunContext,
    feedback: Feedback,
    key: str,
    question: str,
    options: list[Option],
    artifacts: dict[str, tuple[str, Any]],
    *,
    ask_researcher: bool = True,
    stop_on_hard: bool = True,
    again: str = "",
) -> Decision:
    """Show a checkpoint and take the researcher's decision. ``options``: the version built
    first, then the others; ``artifacts``: what the researcher reads, by name, with its schema.

    The built version and the others are ranked by code; the first is recommended. A note
    (the researcher's own words instead of a choice) comes back as ``option_id="note"``: the
    caller builds the checkpoint again with it, at most ``NOTE_ROUNDS`` times.
    ``ask_researcher``: False when the researcher chose not to review this kind of checkpoint:
    it is scored and its options kept, and the recommended way is taken without asking.
    ``stop_on_hard``: an auto run stops at this checkpoint when its hard rules fail.
    ``again``: "same" when building it again broke the same hard rules as before, so building it
    again is no longer the way offered first; "last" when no rebuild is left to offer."""
    shown = rank([o for i, o in enumerate(options) if i == 0 or not o.scorecard.h_failed])
    shown = shown[:MAX_OPTIONS]
    withheld = [o.as_json() for o in options if o not in shown]
    built = options[0]
    prior = load_state(ctx, feedback).get(key, {})
    state = evaluated(ctx, feedback, key, built.scorecard, digest(artifacts))
    for name, (schema, body) in {
        **artifacts,
        f"Scorecard_{key}.json": (SCORECARD_SCHEMA, built.scorecard.as_json()),
        f"Options_{key}.json": (
            OPTIONS_SCHEMA,
            {
                "options": [o.as_json() for o in shown],
                "recommended": shown[0].option_id,
                "withheld": withheld,
            },
        ),
    }.items():
        # With no Platform to show it to (a run driven without one), the outputs keep it.
        with contextlib.suppress(RuntimeError):
            ctx.upload_blocking(name.replace(":", "-"), schema, body)
    ctx.emit(
        "writing.checkpoint_opened",
        {
            "checkpoint": key,
            "scorecard": built.scorecard.as_json(),
            "options": [o.as_json() for o in shown],
            "recommended": shown[0].option_id,
        },
        summary=f"{key}: {question}",
    )
    earlier = [
        k
        for k, v in state.items()
        if _order_of(k) < _order_of(key) and v.get("status") != "approved"
    ]
    recommended = shown[0]
    seen = {"options": [o.as_json() for o in shown], "withheld": withheld}
    # A researcher who chose not to review this kind of checkpoint is still asked when the way
    # it would take breaks a hard rule: a fault is never taken unseen.
    if not ask_researcher and not (stop_on_hard and recommended.scorecard.h_failed):
        state = load_state(ctx, feedback)
        state[key] = {
            **state[key],
            **_scored(recommended.scorecard, state[key].get("status") == "approved"),
            "skipped": True,
            "option": recommended.option_id,
            "by": "agent",
        }
        feedback.save(ctx, STATE, state)
        skipped = Decision(
            checkpoint=key,
            option_id=recommended.option_id,
            approved=False,
            by="agent",
            scorecard=recommended.scorecard.as_json(),
        )
        return skipped.model_copy(update=seen)
    if _policy_applies(ctx, key, built, recommended, earlier, prior):
        decision = _decide(ctx, feedback, key, recommended, "policy", earlier=earlier)
        return decision.model_copy(update=seen)
    decision = _checkpoint_answer(
        ctx,
        feedback,
        key,
        question,
        shown,
        recommended,
        earlier,
        artifacts,
        stop_on_hard,
        bool(built.scorecard.h_failed),
        again,
    )
    return decision.model_copy(
        update={**seen, "scorecard": decision.scorecard or built.scorecard.as_json()}
    )


def _policy_applies(
    ctx: RunContext,
    key: str,
    built: Option,
    recommended: Option,
    earlier: list[str],
    prior: dict[str, Any],
) -> bool:
    """Whether the light-mode policy may approve this checkpoint without asking. All must hold:
    the run is light; the way taken is the one built and no hard rule of it fails; every
    checkpoint before it is approved; and it is not the researcher's own step (the lock, P1).
    A checkpoint that the policy approved and that is built again asks, so re-running the step
    is how the researcher takes the decision back."""
    return (
        ctx.mode == InteractionMode.light
        and ctx.settings.light_policy_approval
        and key != "P1"
        and recommended.option_id == built.option_id
        and not built.scorecard.h_failed
        and not recommended.scorecard.h_failed
        and not earlier
        and prior.get("by") != POLICY_BY
    )


def policy_line(key: str) -> str:
    """The decided line of a policy approval: what was decided and how to reverse it."""
    name = f"{key} ({TITLES[key]})" if key in TITLES else key
    return gate_words.POLICY_LINE.format(name=name)


def policy_lines(state: dict[str, dict[str, Any]]) -> list[str]:
    """One decided line for each checkpoint the policy approved and that still stands."""
    return [
        policy_line(k)
        for k, v in sorted(state.items(), key=lambda kv: (_order_of(kv[0]), kv[0]))
        if v.get("by") == POLICY_BY and v.get("status") == "approved"
    ]


def _scored(card: Scorecard, approved: bool) -> dict[str, Any]:
    """A checkpoint's state as the way taken scores: its status and its rule counts."""
    status = "approved" if approved else "evaluated_fail" if card.h_failed else "evaluated_pass"
    return {"status": status, "h_failed": card.h_failed, "m_score": card.m_score}


def _checkpoint_answer(
    ctx: RunContext,
    feedback: Feedback,
    key: str,
    question: str,
    shown: list[Option],
    recommended: Option,
    earlier: list[str],
    artifacts: dict[str, tuple[str, Any]],
    stop_on_hard: bool,
    built_failed: bool,
    again_state: str = "",
) -> Decision:
    if ctx.mode == InteractionMode.auto:
        # a plan checkpoint the agent takes with a hard rule failing goes on with the rule kept as
        # a limit, as one the researcher keeps does; a written section keeps its rule as a stop
        if recommended.scorecard.h_failed and stop_on_hard and key not in ORDER:
            raise StepError(
                "CHECKPOINT_FAILED",
                f"{key} ({TITLES.get(key, key)}) has hard rules failing, so it is not taken for "
                f"the researcher: {recommended.scorecard.summary()}",
            )
        return _decide(ctx, feedback, key, recommended, "agent", earlier=earlier)
    choices = [
        AskOption(
            id=o.option_id,
            label=(
                f"{o.label} ({o.strategy}; "
                f"{gate_words.HARD_FAILING.format(n=o.scorecard.h_failed)})"
            )[:300],
        )
        for o in shown
    ]
    again = AskOption(id="again", label="Build it again from the same inputs")
    # Every way still breaks a hard rule: none can be taken as it stands, so code recommends
    # building it again rather than a way the steps after it would refuse. A rebuild that broke
    # the same rules as the one before is not offered first again, and once none is left it is
    # not offered: the researcher keeps a way with its failing rules on record, or writes a note.
    broken = bool(recommended.scorecard.h_failed)
    retry = broken and again_state == "same"
    # One way and no rebuild left: the researcher keeps it (with its rules as limits, if it breaks
    # any) or leaves it unapproved, which stops the stage at this gate and says why.
    unapproved = AskOption(
        id="unapproved",
        label="Leave it unapproved: no rebuild is left",
        description=(
            "the paper stops at this plan; reopen the step with a note to rebuild it"
            if key in ORDER
            else "the section stays unapproved"
        ),
    )
    if broken and again_state == "last":
        choices = choices[:3]
        if len(choices) < 2:
            choices.append(unapproved)
    elif broken:
        choices = [*choices[:2], again]
    elif len(choices) < 2:
        choices.append(unapproved if again_state == "last" else again)
    verdict = recommended.scorecard.verdict()
    if retry:
        why = (
            f"Building it again broke the same hard rules ({verdict}), so another rebuild is not "
            "recommended: keeping this way records those rules as its limits. Write a note "
            "instead to have it rebuilt with your note."
        )
    elif broken and again_state == "last":
        why = (
            f"No rebuild is left, and this way breaks a hard rule ({verdict}): keeping it "
            "records that rule as its limit."
        )
    elif broken:
        why = (
            f"Every way still breaks a hard rule ({verdict}), and one that breaks a hard rule is "
            "not taken: code recommends building it again. Write a note instead to have it "
            "rebuilt with your note."
        )
    else:
        why = (
            f"Code recommends {_inline(recommended.label)}: {verdict}. Write a note instead to "
            "have it rebuilt with your note."
        )
    try:
        answer = ctx.ask(
            f"{question} Read {', '.join([*artifacts, f'Scorecard_{key}.json'])}.",
            choices[:3],
            recommended.option_id if retry or again_state == "last" or not broken else "again",
            why
            + (f" {gate_words.KEEP_FAILING}" if built_failed and key in ORDER else "")
            + " The rules of each way: "
            + " | ".join(f"{o.option_id}: {o.scorecard.summary()}" for o in shown),
            # A checkpoint is the researcher's to settle: the step's cap on questions an agent
            # asks must not leave it unapproved with no gate shown. Notes and edits bound it.
            counted=False,
            action="hard_rule_failed" if built_failed else "",
        )
    except AskLimitReached:
        # A run with no way to ask: the recommended way is taken, but no one approved it.
        return _decide(ctx, feedback, key, recommended, "agent", earlier=earlier)
    if answer.params.get("edits") or answer.params.get("choice"):
        _ledger(
            ctx,
            feedback,
            {"gate": key, "action": "edit", "params": answer.params, "by": answer.by, "at": _now()},
        )
        return Decision(
            checkpoint=key, option_id="edit", approved=False, by=answer.by, params=answer.params
        )
    if answer.option_id == "other":
        _ledger(
            ctx,
            feedback,
            {"gate": key, "action": "comment", "note": answer.text, "by": answer.by, "at": _now()},
        )
        return Decision(
            checkpoint=key, option_id="note", approved=False, by=answer.by, note=answer.text
        )
    if answer.option_id in ("again", "unapproved"):
        # With no rebuild left, the caller reads "again" as no way kept.
        return Decision(checkpoint=key, option_id="again", approved=False, by=answer.by)
    chosen = next(o for o in shown if o.option_id == answer.option_id)
    return _decide(ctx, feedback, key, chosen, answer.by, earlier=earlier)


def _decide(
    ctx: RunContext,
    feedback: Feedback,
    key: str,
    chosen: Option,
    by: Literal["researcher", "agent", "policy"],
    *,
    earlier: list[str],
) -> Decision:
    """Approve the chosen way, unless a hard rule of it fails or a checkpoint before it is not
    approved: then it is taken but stays evaluated, and the paper cannot be ready on it."""
    state = load_state(ctx, feedback)
    # The system approves only in auto mode; with a researcher at hand, only they approve, or
    # the light-mode policy, which says so and is never recorded as theirs.
    # A plan checkpoint (P1-P5) the researcher keeps as it stands is approved though a hard rule
    # of it fails: the draft is written only from an approved plan, so the researcher's own
    # choice is what lets it go on. The failing rules stay on the scorecard, in the state and
    # in the ledger. A written section keeps its hard rule as a stop.
    taker = by == "researcher" or (by == "agent" and ctx.mode == InteractionMode.auto)
    accepted = chosen.scorecard.h_failed if taker and key in ORDER else 0
    approved = (
        (not chosen.scorecard.h_failed or bool(accepted))
        and not earlier
        and (by in ("researcher", "policy") or ctx.mode == InteractionMode.auto)
    )
    kept_failing = {"accepted_hard": accepted} if approved and accepted else {}
    policy = {"policy": POLICY, "reverse": policy_line(key)} if by == "policy" else {}
    # The state is the way taken, not the version built first.
    state[key] = {
        **state.get(key, {}),
        **_scored(chosen.scorecard, approved),
        "option": chosen.option_id,
        "by": by,
        "at": _now(),
        **policy,
        **kept_failing,
        **({"waiting_for": earlier} if earlier else {}),
    }
    feedback.save(ctx, STATE, state)
    _ledger(
        ctx,
        feedback,
        {
            "gate": key,
            "action": "approve" if approved else "take",
            "option": chosen.option_id,
            "by": by,
            "actor": "user" if by == "researcher" else "system",
            "at": _now(),
            "checksum": state[key].get("checksum", ""),
            **policy,
            **kept_failing,
        },
    )
    if policy and approved:
        ctx.emit(
            "writing.policy_approved",
            {"checkpoint": key, "policy": POLICY, "reverse": policy["reverse"]},
            summary=policy["reverse"],
        )
    return Decision(
        checkpoint=key,
        option_id=chosen.option_id,
        approved=approved,
        by=by,
        scorecard=chosen.scorecard.as_json(),
    )


def unapproved_plan(ctx: RunContext, feedback: Feedback) -> list[str]:
    """The checkpoints of the plan a draft is written from (the argument, the story and the
    skeleton) that no one has approved: a draft is written only from an approved plan, and what
    the plan lacks is settled upstream, never made up while writing."""
    state = load_state(ctx, feedback)
    return [f"{k} ({TITLES[k]})" for k in ORDER if state.get(k, {}).get("status") != "approved"]


def open_checkpoints(state: dict[str, dict[str, Any]]) -> list[str]:
    """What the paper cannot be ready on: checkpoints not approved, with why."""
    return [
        f"{k} ({TITLES.get(k, k)}) is {v.get('status', 'pending').replace('_', ' ')}"
        + (f", waiting for {', '.join(v['waiting_for'])}" if v.get("waiting_for") else "")
        for k, v in sorted(state.items(), key=lambda kv: (_order_of(kv[0]), kv[0]))
        if v.get("status") != "approved" and not v.get("skipped")
    ]


def plan_scorecard(report: list[Any]) -> Scorecard:
    """The argument plan's checks as P1's scorecard."""
    return Scorecard(
        checkpoint="P1",
        rows=[Row(rule=r.rule, kind=r.kind, passed=r.passed, note=r.detail) for r in report],
    )


def answered(
    ctx: RunContext,
    feedback: Feedback,
    key: str,
    by: Literal["researcher", "agent"],
    keep_failing: bool = False,
) -> bool:
    """A checkpoint shown as an artifact gate (the lock) was approved: it is, unless its hard
    rules fail or one before it is not approved. With ``keep_failing`` (no repair is left, or an
    auto run takes the plan) a plan goes on with its failing hard rules recorded as accepted, as a
    plan checkpoint the researcher keeps. Returns whether it is now approved."""
    state = load_state(ctx, feedback)
    mine = state.get(key, {})
    earlier = [
        k
        for k, v in state.items()
        if _order_of(k) < _order_of(key) and v.get("status") != "approved"
    ]
    hard = mine.get("h_failed") or 0
    kept = hard if keep_failing and key in ORDER else 0
    approved = (not hard or bool(kept)) and not earlier
    state[key] = {
        **mine,
        "status": "approved" if approved else mine.get("status", "evaluated_fail"),
        "by": by,
        "at": _now(),
        **({"waiting_for": earlier} if earlier else {}),
        **({"accepted_hard": kept} if approved and kept else {}),
    }
    feedback.save(ctx, STATE, state)
    return approved


def run_checkpoint(
    ctx: RunContext,
    feedback: Feedback,
    key: str,
    question: str,
    build: Callable[[str | None], tuple[list[tuple[Option, Any]], dict[str, tuple[str, Any]]]],
    rounds: int = NOTE_ROUNDS,
    *,
    ask_researcher: bool = True,
    stop_on_hard: bool = True,
    edit: Callable[[dict[str, Any], dict[str, Any]], tuple[Option, Any, dict[str, tuple[str, Any]]]]
    | None = None,
    mend: Callable[
        [list[dict[str, Any]]], tuple[list[tuple[Option, Any]], dict[str, tuple[str, Any]]] | None
    ]
    | None = None,
) -> tuple[Any, Decision]:
    """Build a checkpoint, show it and return what was taken. ``build(note)`` gives the options,
    each with what it holds, and the artifacts to read; ``note`` is None the first time, then
    the researcher's note ("" to build it again unchanged). After ``rounds`` notes, what was
    built last is kept and the checkpoint stays unapproved.

    ``edit(held, params)``: applies the researcher's own changes (``params``, sent with the
    answer) to what the options hold (``held``, by option id), and gives the edited version as
    an option of its own, scored by the same rules, with its artifacts. It is shown again, first,
    for the researcher to approve, at most ``EDIT_ROUNDS`` times; with ``params["approve"]`` it
    is approved at once when no hard rule of it fails.

    ``mend(failing)``: what is built again when the answer is to build it again and the way
    built breaks hard rules (``failing``, the scorecard's rows of them): only what they name is
    built again, told what fails; None when it cannot place them, and ``build`` runs instead."""
    note: str | None = None
    notes: list[str] = []
    options, artifacts = build(note)
    n = edits = 0
    rebuilt: list[tuple[str, str, str]] | None = None
    while True:
        decision = checkpoint(
            ctx,
            feedback,
            key,
            question,
            [o for o, _ in options],
            artifacts,
            ask_researcher=ask_researcher,
            stop_on_hard=stop_on_hard,
            again=(
                "last"
                if n == rounds
                else "same"
                if rebuilt is not None and rebuilt == _failing_rules(options[0][0])
                else ""
            ),
        )
        held = {o.option_id: x for o, x in options}
        if decision.option_id == "edit":
            if edit is None or edits == EDIT_ROUNDS:
                # Changes the checkpoint cannot take: what was built is kept, unapproved.
                return options[0][1], decision
            edits += 1
            edited, value, artifacts = edit(held, decision.params)
            if decision.params.get("approve") and not edited.scorecard.h_failed:
                # Edited and approved in one answer: the edit holds to every hard rule, so it is
                # approved as it stands, without asking again.
                earlier = [
                    k
                    for k, v in load_state(ctx, feedback).items()
                    if _order_of(k) < _order_of(key) and v.get("status") != "approved"
                ]
                done = _decide(ctx, feedback, key, edited, decision.by, earlier=earlier)
                return value, done.model_copy(update={"params": decision.params})
            options = [
                (edited, value),
                *((o, x) for o, x in options if o.option_id != edited.option_id),
            ]
            continue
        if decision.option_id not in ("note", "again"):
            return held[decision.option_id], decision
        if n == rounds:
            if decision.scorecard.get("h_failed") and key in ORDER:
                # No rebuild is left and the researcher kept no way: the plan stays unapproved,
                # and the draft cannot be written from it, so the stage stops here and says so.
                raise StepError(
                    "CHECKPOINT_UNAPPROVED",
                    f"{key} ({TITLES.get(key, key)}) still breaks a hard rule after every "
                    "rebuild and no way of it was kept: "
                    f"{', '.join(r[0] for r in _failing_rules(options[0][0]))}. Keep a way as it "
                    "stands to record its rules as limits, or reopen the step with a note.",
                )
            return options[0][1], decision
        n += 1
        rebuilt = _failing_rules(options[0][0]) if decision.option_id == "again" else None
        # Every note the researcher gave at this checkpoint is handed on: a rebuild that read
        # only the last one undid what the one before it had asked for.
        if decision.note:
            notes.append(decision.note)
        note = notes_together(notes)
        failing = [
            r
            for r in decision.scorecard.get("rows", [])
            if r.get("kind") == "H" and not r.get("passed")
        ]
        if decision.option_id == "again" and mend is not None and failing:
            # Built again because a hard rule fails: the rebuild is given what fails and where,
            # and mends that, rather than drawing the same inputs again blind.
            mended = mend(failing)
            if mended is not None:
                options, artifacts = mended
                continue
        options, artifacts = build(note)


def _failing_rules(built: Option) -> list[tuple[str, str, str]]:
    """The hard rules a built way breaks, each by rule, place and note."""
    return sorted(
        (r.rule, r.locator, r.note) for r in built.scorecard.rows if r.kind == "H" and not r.passed
    )


def notes_together(notes: list[str]) -> str:
    """The notes a researcher gave at one checkpoint as one note: a single note as it is; more,
    in the order given, each standing unless a later one says otherwise. "" with none (build it
    again unchanged)."""
    if len(notes) < 2:
        return notes[0] if notes else ""
    return (
        "The researcher gave these notes in turn. Each still stands; where two disagree, follow "
        "the later one. " + " ".join(f"({i}) {n}" for i, n in enumerate(notes, start=1))
    )


#: Every checkpoint whose scorecard and options a step returns, by file-safe key.
FILE_KEYS = [
    *ORDER,
    *(
        f"S-{x}"
        for x in (
            "results",
            "discussion",
            "limitations",
            "introduction",
            "related_work",
            "conclusion",
            "front",
        )
    ),
]


def outputs(ctx: RunContext, feedback: Feedback, decisions: list[Decision]) -> dict[str, Any]:
    """What a checkpoint step returns: the state of every checkpoint so far, and each of its own
    checkpoints' scorecard and ranked options."""
    out: dict[str, Any] = {GATE_STATE: load_state(ctx, feedback)}
    for d in decisions:
        name = d.checkpoint.replace(":", "-")
        out[f"Scorecard_{name}.json"] = d.scorecard
        out[f"Options_{name}.json"] = {
            "options": d.options,
            "taken": d.option_id,
            "by": d.by,
            "withheld": d.withheld,
        }
    return out
