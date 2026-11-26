"""The question at the end of a stage: what the agent did on the researcher's behalf and the
problems still open, with the choice to accept or to send the stage back with a note."""

import asyncio
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from pathlib import PurePosixPath

from logos_contract.actions import PermissionPolicy, Presence, Preset

from ..answering import under_answer
from ..ask_text import ASK_MAX_CHARS, with_background
from ..budget import StageCapReached
from ..context import Answer, AskOption
from ..narrate import narrate
from . import requests
from .actions import APPROVE, ASK_SUFFIX, DecisionEntry, InboxItem, InboxKind, Outcome
from .checkpoint import Checkpoint, in_language
from .contract import Actor, ItemState, Workspace
from .host import HarnessHost
from .journal import Journal, StageReview
from .questions import DECIDED_LABEL
from .review import CHECK_THE_FINDINGS, HarnessFinding, Revision, short_text

SEND_BACK = "send_back"
#: The workspace object that keeps the researcher's notes, written only for a researcher's reply.
RESEARCHER_NOTES = "researcher_notes"
_NO_NOTE = "The researcher sent the stage back and did not say what to change."
#: The note of a round the harness opens when the researcher accepts over an open request.
_OPEN_REQUESTS = "The researcher accepted while a request of theirs was still open."
#: What opens the agent's answer to the researcher's last note, when the question comes again.
REPLY_LABEL = "The agent's answer to your note:"
REQUESTS_LABEL = requests.LABEL
#: What the answer to a note says when no tool did anything, and what opens the agent's own words.
NOTHING_DONE = "- the tools did nothing"
AGENT_SAYS = "The agent says:"
#: The workspace object that keeps what the agent changed from a note when the review closed with
#: no second question; the research ledger carries each line to the next stage's first screen.
AGENT_CHANGES = "agent_changes"
#: The ids of the carried lines the first screen of this stage already showed.
AGENT_CHANGES_SHOWN = "agent_changes_shown"
#: The workspace object that keeps the decided lines of this stage a gate already showed, so a
#: later gate or the review question does not show them again.
DECIDED_SHOWN = "decided_shown"
#: The ledger subject of such a line.
NOTE_REPLY = "note_reply"
CHANGED_FROM_NOTE = 'From your note "'
CHANGED_UNDO = " To change it, answer at the next question or in the next stage's review note."
#: The one line of what an earlier stage left of the researcher's requests: how many, how many
#: done, declined (with each reason in short form), already on record, not done, answered in the
#: agent's own words, and any other; a part with none is left out.
STEP_LINE = "{n} requests at the {stage} step: {parts}"
STEP_DONE = "{n} done"
STEP_DECLINED = "{n} declined"
STEP_WHY = " ({why})"
STEP_RECORDED = "{n} already recorded"
STEP_LEFT = "{n} not done"
STEP_WORDS = "{n} answered in the agent's words"
STEP_OTHER = "{n} other"
#: The most characters of one declined reason in that line, and the most reasons it names.
STEP_WHY_CHARS = 40
STEP_WHY_MAX = 3
_STATE = re.compile(
    rf'": (?P<said>{re.escape(requests.DONE_BY)}.+|{re.escape(requests.NOT_DONE_BUDGET)}'
    rf"|{re.escape(requests.STILL_OPEN)})\.{re.escape(CHANGED_UNDO)}$",
    re.S,
)
_DECLINED = re.compile(
    rf"^{re.escape(requests.DECLINED_HEAD)}.*?{re.escape(requests.DECLINED_MID)}(?P<why>.*?)"
    rf"{re.escape(requests.DECLINED_UNDO)}$",
    re.S,
)
_RECORDED = re.compile(
    rf"^{re.escape(requests.RECORDED_HEAD)}.*?{re.escape(requests.DECLINED_MID)}"
    rf"{re.escape(requests.ALREADY_RECORDED)}.*?{re.escape(requests.RECORDED_UNDO)}$",
    re.S,
)


_TALLY = ("n", "done", "declined", "recorded", "left", "words", "other")


def _short_reason(why: str) -> str:
    """A declined request's reason in one short phrase for the step line; an older reply wrote
    ``declined: `` before it."""
    said = why.removeprefix(requests.DECLINED_WORDS)
    return short_text(said.translate({ord(c): " " for c in "();"}), STEP_WHY_CHARS)


def collapse_earlier(lines: Sequence[tuple[str, str]], stage: str) -> list[str]:
    """The lines of what the agent decided about the researcher's requests, as the first screen of
    ``stage`` shows them: each ``(text, written by)`` of another stage that is a request's reply
    line counts into one line for that stage (``STEP_LINE``); every other line stays whole. A
    request line that is none of the known forms counts as "other", never dropped."""
    counts: dict[str, dict[str, int]] = {}
    reasons: dict[str, list[str]] = {}
    out: list[str] = []
    heads = (CHANGED_FROM_NOTE, requests.DECLINED_HEAD, requests.RECORDED_HEAD)
    for text, by in lines:
        if by in ("", stage) or not text.startswith(heads):
            out.append(text)
            continue
        c = counts.setdefault(by, dict.fromkeys(_TALLY, 0))
        c["n"] += 1
        state = _STATE.search(text) if text.startswith(CHANGED_FROM_NOTE) else None
        if state is not None and state["said"].startswith(requests.DONE_BY):
            c["done"] += 1
        elif state is not None:
            c["left"] += 1
        elif text.startswith(CHANGED_FROM_NOTE):
            c["words"] += 1  # the agent's own account of the note, not a state of one request
        elif _RECORDED.search(text):
            c["recorded"] += 1
        elif (declined := _DECLINED.search(text)) is not None:
            c["declined"] += 1
            why = _short_reason(declined["why"])
            if why and why.casefold() not in {x.casefold() for x in reasons.get(by, [])}:
                reasons.setdefault(by, []).append(why)
        else:
            c["other"] += 1
    for by, c in counts.items():
        said = reasons.get(by, [])
        why = "; ".join(said[:STEP_WHY_MAX]) + ("; ..." if len(said) > STEP_WHY_MAX else "")
        parts = [
            STEP_DONE.format(n=c["done"]) if c["done"] else "",
            STEP_DECLINED.format(n=c["declined"]) + (STEP_WHY.format(why=why) if why else "")
            if c["declined"]
            else "",
            STEP_RECORDED.format(n=c["recorded"]) if c["recorded"] else "",
            STEP_LEFT.format(n=c["left"]) if c["left"] else "",
            STEP_WORDS.format(n=c["words"]) if c["words"] else "",
            STEP_OTHER.format(n=c["other"]) if c["other"] else "",
        ]
        out.append(STEP_LINE.format(n=c["n"], stage=by, parts=", ".join(p for p in parts if p)))
    return out


def _not_carried(ws: Workspace, kept: Sequence[str]) -> list[str]:
    """The decided lines of the requests the agent declined or found already on record, not yet
    among the lines carried to the next stage: they carry too, so its first screen counts them."""
    return [x for x in requests.declined_lines(ws) if x not in kept]


def asks_at_the_end(policy: PermissionPolicy, stage_key: str) -> bool:
    """True when the researcher is present and the stage runs under ``milestones``: the agent
    acted alone on content and drafting, so the end of the stage is where it answers for it.
    ``co_work`` asked before each action, ``autopilot`` chose to run on its own, and a researcher
    who is away answers nothing."""
    preset = policy.presets.get(stage_key, Preset.milestones)
    return policy.presence is Presence.present and preset is Preset.milestones


def _action_words(action: str, checkpoints: Mapping[str, Checkpoint]) -> str:
    checkpoint = checkpoints.get(action)
    if checkpoint is not None:
        return checkpoint.decides.rstrip(".")
    return action.partition(".")[2].replace("_", " ")


def done_lines(items: Sequence[InboxItem], checkpoints: Mapping[str, Checkpoint]) -> list[str]:
    """One line for each action the agent did and left for review, in the order it first did it,
    with the count when it did it more than once. The lines come from the checkpoint words of the
    action: no argument, row or number of the call reaches them."""
    counts: dict[str, int] = {}
    for item in items:
        if item.kind is InboxKind.review_batch:
            counts[item.action] = counts.get(item.action, 0) + 1
    return [
        f"{_action_words(action, checkpoints)} ({n} times)"
        if n > 1
        else _action_words(action, checkpoints)
        for action, n in counts.items()
    ]


def pass_words(entries: Sequence[DecisionEntry], checkpoints: Mapping[str, Checkpoint]) -> str:
    """What the tools did in one pass of the agent, from the decision log: the actions that ended
    done, and those that were refused, each in the checkpoint words of the action with its count.
    The agent's own account of the pass never adds to it."""
    done: dict[str, int] = {}
    refused: dict[str, int] = {}
    why: dict[str, str] = {}  # the last reason a rule gave, not the researcher's own words
    for entry in entries:
        if entry.action.endswith(f".{ASK_SUFFIX}"):
            continue
        kind = {Outcome.done: done, Outcome.refused: refused}.get(entry.outcome)
        if kind is not None:
            kind[entry.action] = kind.get(entry.action, 0) + 1
        if kind is refused and entry.reason and entry.answered_by != "researcher":
            why[entry.action] = short_text(" ".join(entry.reason.split()), 120)

    def line(prefix: str, action: str, n: int) -> str:
        said = _action_words(action, checkpoints) + (f" ({n} times)" if n > 1 else "")
        return f"- {prefix}{said}" + (f" [{why[action]}]" if prefix and action in why else "")

    return "\n".join(
        [
            *(line("", a, n) for a, n in done.items()),
            *(line("refused: ", a, n) for a, n in refused.items()),
        ]
    )


def _open_item(text: str, width: int) -> str:
    """An open item in at most ``width`` characters. A note or a missing part behind a prefix is
    shown whole or not at all: when the item is too long, only the plain sentence before the
    prefix stays."""
    line = " ".join(text.split())
    if len(line) <= width:
        return line
    for prefix in (" What the agent reported: ", " What is missing: "):
        head, found, _ = line.partition(prefix)
        if found:
            return short_text(head, width)
    return short_text(line, width)


#: The question stays near this many characters: the lists shrink, step by step, until it fits.
_QUESTION_BUDGET = 1000
#: (actions listed, problems listed, characters of one problem or open item).
_SHRINKS = ((5, 3, 170), (4, 2, 150), (3, 2, 120), (2, 1, 100), (1, 1, 80))
#: The most things the question tells the student; the rest is in the stage report.
POINTS_MAX = 3
#: The one-line verdict that opens the question, and the line that points to the report.
VERDICT_READY = "This stage is ready to accept."
VERDICT_OPEN = "{n} thing{s} to know before you accept this stage:"
MORE_IN_REPORT = "- and {n} more in the stage report"
_POINT_CHARS = 170
#: With the agent's account first, each limit is shorter so the prompt still fits the gate.
_OWN_POINT_CHARS = 110
#: The room the gate keeps for a decision mark and the line that points to the report.
_ACCOUNT_TAIL = 40
#: The shortest account the gate still has room for, whatever code's limits take.
_ACCOUNT_FLOOR = 200


def own_limits(unmet: Sequence[str], risks: Sequence[str]) -> str:
    """Code's limits that follow the agent's account at the gate: what is not finished and the
    problems the review left open, at most ``POINTS_MAX`` of them and then a count (S6)."""
    limits = [
        *(f"Not finished: {_open_item(u, _OWN_POINT_CHARS)}" for u in unmet),
        *(f"Open problem: {short_text(r, _OWN_POINT_CHARS)}" for r in risks),
    ]
    body = "\n".join(f"- {p}" for p in limits[:POINTS_MAX])
    if len(limits) > POINTS_MAX:
        body += "\n" + MORE_IN_REPORT.format(n=len(limits) - POINTS_MAX)
    return body


def account_room(unmet: Sequence[str], risks: Sequence[str]) -> int:
    """The characters the agent's account may take. The gate shows ``ASK_MAX_CHARS`` and cuts the
    end, and code's limits follow the account, so the account gets what they leave: that is the
    one bound, and it is the gate's, not a length chosen for the account."""
    limits = own_limits(unmet, risks)
    return max(_ACCOUNT_FLOOR, ASK_MAX_CHARS - _ACCOUNT_TAIL - len(limits) - 1)


def _account(reply: str) -> str:
    """The part of ``reply`` the researcher reads first: the agent's own account, written in their
    language, when it gave one; else what the tools did. The tools' tally, with the words of each
    rule that refused a call (written for the agent), stays whole in the background."""
    _, found, said = reply.partition(f"\n{AGENT_SAYS} ")
    return said.strip() if found and said.strip() else reply


def question_words(
    lines: Sequence[str],
    risks: Sequence[str],
    rounds: int,
    last: bool,
    unmet: Sequence[str] = (),
    summary: Sequence[str] = (),
    reads: Sequence[str] = (),
    reply: str = "",
    asked: Sequence[str] = (),
    decided: Sequence[str] = (),
    own: str = "",
) -> str:
    """The question the student reads: a one-line verdict and at most ``POINTS_MAX`` things they
    should know or still owe, in this order: the agent's answer to their note, their requests
    with their state, what is not finished, what the agent decided in place of a question and
    has not shown before (``decided``), what the stage's own code decided (``summary``), and the
    problems the independent review left open. Everything else (the actions the agent took
    alone, the other findings, the rounds, what accepting leaves) follows a background line:
    the record and the stage report keep it, and the options say what each choice does.

    With ``own`` (the agent's account of its work, in the run's language) it opens the question
    in place of the verdict and the points; code's limits follow it: what is not finished and the
    problems the review left open, at most ``POINTS_MAX`` of them and then a count (S6)."""
    if own:
        body = "\n".join(x for x in (own.strip(), own_limits(unmet, risks)) if x)
        full = _full_words(lines, risks, rounds, last, unmet, summary, reads, reply, asked, decided)
        return with_background(body, full)
    points = [
        *([f"{REPLY_LABEL} {short_text(_account(reply), _POINT_CHARS)}"] if reply else []),
        *asked,
        *(f"Not finished: {_open_item(u, _POINT_CHARS)}" for u in unmet),
        *decided,
        *(short_text(s, _POINT_CHARS) for s in summary),
        *(f"Open problem: {short_text(r, _POINT_CHARS)}" for r in risks),
    ]
    shown, more = points[:POINTS_MAX], len(points) - POINTS_MAX
    head = (
        VERDICT_OPEN.format(n=len(points), s="" if len(points) == 1 else "s")
        if points
        else VERDICT_READY
    )
    body = "\n".join([head, *(f"- {p.removeprefix('- ')}" for p in shown)])
    if more > 0:
        body += "\n" + MORE_IN_REPORT.format(n=more)
    full = _full_words(lines, risks, rounds, last, unmet, summary, reads, reply, asked, decided)
    return with_background(body, full)


def _full_words(
    lines: Sequence[str],
    risks: Sequence[str],
    rounds: int,
    last: bool,
    unmet: Sequence[str] = (),
    summary: Sequence[str] = (),
    reads: Sequence[str] = (),
    reply: str = "",
    asked: Sequence[str] = (),
    decided: Sequence[str] = (),
) -> str:
    """The whole question, trimmed to about ``_QUESTION_BUDGET`` characters, for the record. What
    is cut shows as a count; the full findings stay in the review record. ``asked`` is each
    request of the researcher with its state; it is never cut. ``decided`` is what the agent took
    in place of a question: it opens the question and is never cut."""
    for shown_lines, shown_risks, width in _SHRINKS:
        shown_summary = shown_risks + 1
        text = _question(
            lines[:shown_lines],
            len(lines) - shown_lines,
            [short_text(r, width) for r in risks[:shown_risks]],
            len(risks) - shown_risks,
            [_open_item(u, width) for u in unmet],
            rounds,
            last,
            [short_text(s, width) for s in summary[:shown_summary]],
            len(summary) - shown_summary,
            reads,
            short_text(reply, width * 2) if reply else "",
            asked,
            decided,
        )
        if len(text) <= _QUESTION_BUDGET + sum(len(a) for a in (*asked, *decided)):
            return text
    return text


def _document_names(files: Sequence[str]) -> str:
    """The documents a question points to by name, as a researcher calls them: the file
    ``data_card.md`` is "the data card"."""
    names = [f"the {PurePosixPath(f).stem.replace('_', ' ').replace('-', ' ')}" for f in files]
    return " and ".join(names) if len(names) < 3 else f"{', '.join(names[:-1])} and {names[-1]}"


def _question(
    lines: Sequence[str],
    more_lines: int,
    risks: Sequence[str],
    more_risks: int,
    unmet: Sequence[str],
    rounds: int,
    last: bool,
    summary: Sequence[str] = (),
    more_summary: int = 0,
    reads: Sequence[str] = (),
    reply: str = "",
    asked: Sequence[str] = (),
    decided: Sequence[str] = (),
) -> str:
    parts = []
    if decided:
        parts += [DECIDED_LABEL, *(f"- {x}" for x in decided)]
    if reply:
        parts.append(f"{REPLY_LABEL} {reply}")
    if asked:
        parts += [REQUESTS_LABEL, *asked]
    if summary:
        parts += [*summary]
        if more_summary > 0:
            # the document that holds them, when the researcher can open it now
            where = (
                f"in {_document_names(reads)}, open now" if reads else "in the result of this stage"
            )
            parts.append(f"- and {more_summary} more, {where}")
    if lines:
        parts += ["The agent did this for you without asking first:", *(f"- {x}" for x in lines)]
        if more_lines > 0:
            parts.append(f"- and {more_lines} more kind{'s' if more_lines > 1 else ''} of action")
    if unmet:
        parts += [
            "These are not finished:",
            *(f"- {line}" for line in unmet),
            "Accepting leaves them as gaps. To settle one, send the stage back with a note.",
        ]
    if risks:
        parts += ["The independent review left these problems open:"]
        parts += [f"- {risk}" for risk in risks]
        if more_risks > 0:
            parts.append(f"- and {more_risks} more")
        parts.append(CHECK_THE_FINDINGS)
    if rounds:
        parts.append(f"You have sent this stage back {rounds} time{'s' if rounds > 1 else ''}.")
    if last:
        parts.append(
            "The stage is not sent back again. A note you write now is kept as an open gap in "
            "the result."
        )
    else:
        parts.append(
            "Accept the stage as it is, or send it back with a note that says what to change."
        )
    return "\n".join(parts)


def _unmet(journal: Journal, review: StageReview) -> dict[str, str]:
    """The items the agent handed to the researcher that are still unmet and not yet answered,
    with the reason each one is open."""
    state = journal.state
    still = {k for k, s in state.status.items() if s.state is ItemState.needs_you}
    return {
        item.object_ref: item.question
        for item in state.inbox
        if item.kind is InboxKind.needs_you
        and item.object_ref in still
        and item.object_ref not in review.item_answers
    }


RECOMMENDED_MARK = " (recommended)"


def _options(last: bool, framed: bool = False) -> list[AskOption]:
    if not framed:
        send_back = "Keep my note as an open gap" if last else "Send it back: I will type a note"
        return [
            AskOption(id=APPROVE, label="Accept the stage as it is"),
            AskOption(id=SEND_BACK, label=send_back),
        ]
    accept = "Accept the stage"
    send_back = "Keep my note as a gap" if last else "Send back with a note"
    return [
        AskOption(
            id=APPROVE,
            label=f"{accept}{RECOMMENDED_MARK}",
            description="The stage ends with the work as it is; what is still open stays a "
            "stated gap and the automatic checks' results are kept.",
        ),
        AskOption(
            id=SEND_BACK,
            label=send_back,
            description=(
                "Your note stays as an open gap of the stage."
                if last
                else "The agent works on your note, then the question comes again."
            ),
        ),
    ]


def _note_of(answer: Answer) -> str | None:
    """The researcher's note when the answer sends the stage back, else ``None``. A typed text
    sends it back whatever option carries it."""
    text = answer.text.strip()
    if answer.option_id == SEND_BACK:
        return text or _NO_NOTE
    if answer.option_id != APPROVE and text:
        return text
    return None


async def ask_stage_review(
    ctx: HarnessHost,
    journal: Journal,
    ws: Workspace,
    checkpoints: Mapping[str, Checkpoint],
    *,
    review_object: str,
    revise: Callable[[list[HarnessFinding]], Awaitable[Revision]] | None,
    after_revise: Callable[[], Awaitable[None]],
    max_rounds: int,
    policy_chosen: bool = False,
    summary: Callable[[Workspace], list[str]] | None = None,
    on_accepted: Callable[[Workspace], None] | None = None,
    on_note: Callable[[Workspace, str], None] | None = None,
    header: str = "",
    reads: Sequence[str] = (),
    once: bool = False,
    split_note: bool = False,
    on_approved: Callable[[Workspace, str], None] | None = None,
    owes: Callable[[Workspace], bool] | None = None,
    account: Callable[[str, int], Awaitable[str]] | None = None,
    limits: Callable[[Workspace], list[str]] | None = None,
) -> None:
    checkpoints = in_language(checkpoints, getattr(ctx, "language", "en"))
    """``account`` (the run's ``outcome_tasks``) writes the agent's own account of the stage from
    the facts code gives it and the room the gate leaves it (``account_room``), in the run's
    language, or returns nothing; the question then opens with that account and code's limits
    follow it (``question_words``). Without it, or when it returns nothing, the question is code's.
    ``limits`` gives the stage's table limits, which join the facts the account is written from.

    ``on_approved`` gets the workspace and the id of the gate when the researcher accepts, before
    ``on_accepted``: what the stage handed over without an approval is theirs from then on.

    ``owes`` says whether the stage still hands over a decision of the researcher that nobody has
    approved. Under ``once`` a note is revised one time and the question does not come again; with
    something owed it comes again once after that revision, so the researcher approves or refuses
    what the stage hands over instead of the stage ending with it unapproved.

    With ``split_note`` a note is one request for each numbered part or line of it, and its
    reply under ``once`` is one line for each of them.

    With ``once`` (only owed gates are asked) the stage is asked one round: a note is revised
    once and the agent's answer to it goes to the gaps, with no second question. The lines of what
    the agent decided in place of a question (``HarnessState.decided``) join the lines it did.

    Ask the researcher once, near the end of the stage, about what the agent did for them and
    what the stage's code decided (``summary``). Accept ends the question and runs ``on_accepted``
    only when the researcher gave the answer. A note goes to ``revise`` as the researcher's
    instruction and the question comes again with the agent's answer, whether the note changed
    anything or not, at most ``max_rounds`` times; a note after that, or in a stage with no revise
    step (whose question says so), stays as a gap and the run goes on. A stage with nothing left
    for review and no summary asks nothing. A note is written to the
    workspace as the researcher's only when the researcher gave the answer; ``on_note`` then reads
    it by code, off the event loop, before the revision."""
    state = journal.state
    review = state.stage_review or StageReview()
    state.stage_review = review
    forced = False  # the one extra round after an accept over an open request
    from_note: list[str] = []  # the ids of the requests the last note made
    # set when a revision ran out of budget with requests open: the question comes again once,
    # so the researcher reads what was done and what was not before the stage goes on
    asked_again = reasked = False
    revised_note = ""  # the note the last revision acted on

    def settle_once() -> None:
        """What a one-round review leaves once it ends: the gap with the agent's answer, and the
        lines of what each request came to, which the next screen shows."""
        nonlocal asked_again
        asked_again = False
        note = revised_note
        review.gaps.append(f"the agent's answer to the note {note!r}: {review.reply}")
        # the one round ends here, so the student reads what changed at the next screen
        if split_note and len(from_note) > 1:
            # each request shows where it stands; a declined one has its own line already
            shown = requests.reply_lines(
                ws,
                from_note,
                CHANGED_FROM_NOTE,
                CHANGED_UNDO,
                requests.checkpoint_words(checkpoints),
            )
        else:
            shown = [f'{CHANGED_FROM_NOTE}{short_text(note, 160)}": {review.reply}{CHANGED_UNDO}']
        kept = list(ws.get(AGENT_CHANGES) or [])
        for line in shown:
            ws.note_decided(line)
        ws.put(AGENT_CHANGES, [*kept, *shown, *_not_carried(ws, [*kept, *shown])], Actor.code)

    def close_left_open() -> bool:
        """Close each request still open as not done, visibly: the budget event and one decided
        line for each, shown at the next question. True when any was open."""
        closed = requests.close_unfinished(ws)
        if not closed:
            return False
        ctx.emit(
            f"{getattr(ctx, 'engine_key', '')}.revise.budget",
            {"requests": closed, "unfinished": len(closed)},
            summary=narrate(
                ctx,
                "revise.budget",
                f"no revision left: {len(closed)} request(s) not done",
                count=len(closed),
            ),
        )
        shown = requests.reply_lines(
            ws,
            closed,
            CHANGED_FROM_NOTE,
            CHANGED_UNDO,
            requests.checkpoint_words(checkpoints),
        )
        kept = list(ws.get(AGENT_CHANGES) or [])
        for line in shown:
            ws.note_decided(line)
        ws.put(AGENT_CHANGES, [*kept, *shown, *_not_carried(ws, [*kept, *shown])], Actor.code)
        return True

    left_asked = left_done = False  # the question came again, once, after a request was left open

    while not review.closed:
        did = done_lines(state.inbox, checkpoints)
        shown_before = set(ws.get(DECIDED_SHOWN) or [])
        fresh = [x for x in state.decided if x not in shown_before]
        lines = [*did, *fresh]
        # what the agent decided opens the question, apart from what it did
        unmet = _unmet(journal, review)
        decided = summary(ws) if summary is not None else []
        # a line of what the agent decided is no reason to ask: it joins the next owed question
        if (
            not (did if once else lines)
            and not unmet
            and not decided
            and not requests.open_of(ws)
            and not asked_again
            and not left_asked
        ):
            review.closed = True
            break
        # a stage with no revise step cannot act on a note: the question says so
        last = review.rounds >= max_rounds or revise is None
        risks = [r["failure_scenario"] for r in (state.review or {}).get("known_risks", [])]
        if fresh:
            ws.put(DECIDED_SHOWN, sorted(shown_before | set(fresh)), Actor.code)
        asked_lines = requests.lines(ws, words=requests.checkpoint_words(checkpoints))
        own = ""
        if account is not None:
            facts = "\n".join(
                [
                    *(f"- did: {x}" for x in did),
                    *(f"- decided: {x}" for x in decided),
                    *(f"- decided in place of a question: {x}" for x in fresh),
                    *(f"- not finished: {x}" for x in unmet.values()),
                    *(f"- open problem: {x}" for x in risks),
                    *(f"- limit of the table: {x}" for x in (limits(ws) if limits else [])),
                    *(f"- your request state: {x}" for x in asked_lines),
                    *(
                        [f"- answer to the researcher's note: {review.reply}"]
                        if review.reply
                        else []
                    ),
                ]
            )
            own = await account(facts, account_room(list(unmet.values()), risks))
        answer = await ctx.ask_async(
            question_words(
                did,
                risks,
                review.rounds,
                last,
                list(unmet.values()),
                decided,
                reads,
                review.reply,
                asked_lines,
                fresh,
                own,
            ),
            _options(last, framed=bool(header)),
            APPROVE,
            (
                "Your permission settings let the agent act on its own on this kind of work. This "
                "is where you can answer it."
                if policy_chosen
                else "The agent did this work on its own, and this is where you can answer it."
            ),
            counted=False,
            **({"header": header} if header else {}),
        )
        if answer.by != "researcher":
            review.closed = True
            if asked_again:
                settle_once()
            break
        left_asked = False
        note = _note_of(answer)
        for key in unmet:
            review.item_answers[key] = "left as a gap" if note is None else f"note: {note}"
        if note is None and requests.open_of(ws) and (last or forced):
            # an accept is never soft: no revision is left for what is still open, so each request
            # is closed as not done where the researcher reads it, and the question comes again
            # once; none is carried open
            if close_left_open() and not left_done:
                left_asked = left_done = True
                continue
        if note is None and not (requests.open_of(ws) and not last and not forced):
            review.closed = review.accepted = True
            if asked_again:
                settle_once()
            with under_answer(answer.ref("stage_review")):
                if on_approved is not None:
                    on_approved(ws, answer.gate_id)
                if on_accepted is not None:
                    on_accepted(ws)
            break
        if note is None:
            # accepting over an open request: the agent answers each one first, then the
            # question comes again with the state of each. This happens once; after it, what is
            # still open is carried as a blocking known risk and the stage goes on.
            note, forced = _OPEN_REQUESTS, True
        else:
            if asked_again:
                settle_once()  # what the last revision did stays shown whatever comes next
            # a request the note names by its id is reopened by the researcher's own words
            requests.reopen(ws, note)
            # kept whole as a request even at the last round: with no revision left it is
            # carried as a blocking known risk instead of a plain gap
            made = requests.add(
                ws, requests.split(note) if split_note else [note], getattr(ctx, "engine_key", "")
            )
            from_note = [r["id"] for r in made]
        review.rounds += 1
        review.notes.append(note)
        with under_answer(answer.ref("stage_review")):
            ws.put(RESEARCHER_NOTES, {"notes": list(review.notes)}, Actor.user)
        journal.save()
        if on_note is not None and note not in (_OPEN_REQUESTS, _NO_NOTE):
            # the researcher's own words, read by code before the agent revises
            await asyncio.to_thread(on_note, ws, note)
            journal.save()
        if last:
            # a note at the last round has no revision: its requests are closed as not done
            if close_left_open() and not left_done:
                left_asked = left_done = True
                continue
            review.closed = True
            break
        before = len(journal.state.entries)
        try:
            revision = await revise(requests.findings(ws, review_object))
        except StageCapReached:
            review.gaps.append(f"researcher's note not acted on, the stage cap was reached: {note}")
            review.closed = True
            break
        await after_revise()
        # the question comes again with the agent's answer, whether or not anything changed:
        # the researcher reads why and decides, at most ``max_rounds`` times
        # code states what the tools did; the agent's words follow, after it, as its own account
        done = pass_words(journal.state.entries[before:], checkpoints)
        done = done or NOTHING_DONE
        review.reply = f"{done}\n{AGENT_SAYS} {revision.reply}" if revision.reply else done
        revised_note = note
        if requests.open_of(ws) and (revision.out_of_budget or once):
            # no request stays open for lack of a turn, or when this one round was the only one:
            # code closes each as not done, says so, and the question comes again (once) so the
            # researcher sees what was done and what not
            closed = requests.close_unfinished(ws)
            ctx.emit(
                f"{getattr(ctx, 'engine_key', '')}.revise.budget",
                {"requests": closed, "unfinished": len(closed)},
                summary=narrate(
                    ctx,
                    "revise.budget",
                    f"revision ended: {len(closed)} request(s) not done",
                    count=len(closed),
                ),
            )
            if once and not reasked:
                reasked = asked_again = True
        if once and not reasked and owes is not None and owes(ws):
            # the note was answered, yet a decision only the researcher can settle is still handed
            # over unapproved: the question comes again once, with what the revision did
            reasked = asked_again = True
        if once:
            if asked_again:
                journal.save()
                continue
            review.closed = True
            settle_once()
        journal.save()
    if requests.open_of(ws) or requests.unfinished(ws):
        # what the researcher asked and the stage did not close is a blocking finding of the
        # stage: the Platform carries it forward as an obligation
        state.review = requests.carry(state.review, ws, review_object)
    journal.save()
