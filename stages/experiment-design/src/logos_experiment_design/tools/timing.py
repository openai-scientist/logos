"""confirm_timing: the researcher says, in one question over the columns, which columns came before
the exposure.

Data alone cannot tell a confounder from a mediator, a collider or a proxy. The plan adjusts only
for the columns the timeline confirms before the exposure; a tier a model proposed places no
column. A claim that depends on an unconfirmed tier must not read as settled, so the plan states
whether the timing is confirmed and, when it is not, carries a limitation that says so.

Code asks only about the columns that matter: those of the wide set the timeline does not confirm
and whose relation with the exposure passed the screen. They are ranked by that relation, the
strongest first. One question lists every one that a verdict can flip on (a column outside the
planned set) and at most ``max_questions`` of the others, and the researcher answers each listed
column with one word. Every other column keeps the code default and is listed in the plan with its
reason.

Only the researcher's recorded reply, or a tier the timeline confirms, settles the timing. A
model's reply confirms nothing. Before the lock the question must be settled.

The same question also asks the order of each exposure and outcome
of a selected hypothesis that the timeline leaves open, ahead of the columns. An order nobody
confirms holds the claim at an association. A line shows a passage only when a document backs it:
without evidence the researcher gets no hint."""

from __future__ import annotations

from dataclasses import replace
from itertools import product
from typing import Any, NamedTuple

from logos_contract.actions import ActionGroup, ActionType
from logos_contract.artifacts import EarlierAnswer, carried_from, carried_ref
from logos_contract.handoff_decisions import COLUMN_TIME, in_force
from logos_contract.words import TIER_WORDS
from logos_engine import AskOption, Tool, statements
from logos_engine.answering import current_answer_ref
from logos_engine.context import RunContext
from logos_engine.decisions import of_workspace, researcher_answer
from logos_engine.harness import (
    Actor,
    Ask,
    HarnessTool,
    QuestionRefused,
    Workspace,
    current_workspace,
    frame,
    settled_answer,
    where_answered,
)
from logos_engine.harness.questions import owed as asks_only_owed
from pydantic import BaseModel

from logos_experiment_design import covariates, ledger, lines_words
from logos_experiment_design.earlier import (
    OTHER_QUESTION,
    earlier_timing,
    offered,
    settled_for,
    settled_orders,
)
from logos_experiment_design.timing import (
    AFTER,
    BEFORE,
    CHANGED,
    DECISION_KINDS,
    KEY,
    LEFT_OUT,
    NOT_CONFIRMED,
    REOPEN,
    RESEARCHER,
    TIMING_FORK,
    Ranked,
    adjusting_ids,
    answered_cannot_tell,
    candidates_of,
    cannot_place_orders,
    held_in_plan,
    impact_of,
    open_orders,
    order_key,
    p_values,
    planned_set,
    ranked_columns,
    unconfirmed_columns,
    unscreened_columns,
    untested_columns,
)
from logos_experiment_design.tools.common import ask_researcher, refuse
from logos_experiment_design.tools.dag import _variables_of_claim, limitations
from logos_experiment_design.tools.decision import DECLINE
from logos_experiment_design.workbench import outlook
from logos_experiment_design.workspace import (
    dataset_timeline,
    hypotheses_of,
    hypothesis_of,
    limits_of,
    mapping,
    put,
    variables_of,
)

#: The tool puts the questions itself and records only a researcher's reply, so the action passes
#: the pipeline without a question of its own: a second one would ask the same thing twice.
CONFIRM_TIMING = ActionType(name="experiment_design.confirm_timing", group=ActionGroup.read_compute)
#: The recorded choice of a column the researcher placed on the other side of the code default;
#: the others are ``agree``, ``unknown`` and ``no_researcher``.
ALTERNATIVE = "alternative"
#: The option that answers column by column, with one word per column in the params; the other
#: option is ``DECLINE``, "I don't know any of them".
ANSWER = "answer"
#: The option, listed first when an agent proposed an order for a listed column, that takes each
#: proposal as the researcher's word; a column they send in the params keeps their own word.
ACCEPT_PROPOSED = "accept_proposed"
UNKNOWN = "unknown"
WORDS = (BEFORE, AFTER, UNKNOWN)


def _word(raw: Any) -> Any:
    """``raw`` as one of ``WORDS``: ``changed``, the older word for ``after``, is read as it."""
    word = raw.strip().lower() if isinstance(raw, str) else raw
    return AFTER if word == CHANGED else word


#: How many times the question is put again after an answer code cannot read; then every listed
#: column reads ``unknown``.
REASKS = 1
WHY = (
    "You know how and when each column was recorded; where a document of this run dates a column, "
    "its passage is shown beside it."
)
IDEA = (
    "A column that the exposure changed is part of its effect, not a confounder. Adjusting for it "
    "hides that effect, and the data cannot tell which columns came first (Hernan and Robins, "
    "2020)."
)
RISK = (
    "If the timing is wrong, the result is biased by the column: by adjusting for a column the "
    "exposure changed, or by leaving out a confounder."
)
#: How many names a line of the page lists before it counts the rest.
SHOWN = 12
#: The words read from a researcher's typed reply, by column: ``[word, quote]``.
TYPED = "timing_typed_reply"
#: The sentence that asks the order of each exposure and its outcome.
ORDER_SENTENCE = "Was each outcome recorded before or after its exposure?"


class TimingArgs(BaseModel):
    pass


def _listed(names: list[str]) -> str:
    if not names:
        return "nothing"
    more = f" and {len(names) - SHOWN} more" if len(names) > SHOWN else ""
    return ", ".join(names[:SHOWN]) + more


def _causal_with_diagram(ws: Workspace, hid: str) -> bool:
    hypothesis = hypothesis_of(ws, hid)
    return (
        hypothesis is not None
        and hypothesis["claim_type"] == "causal"
        and hid in mapping(ws, "dags")
    )


def _exposures(ws: Workspace, listed: list[Ranked]) -> str:
    names: list[str] = []
    for hid in dict.fromkeys(h for item in listed for h in item.hypotheses):
        names += [n for n in (hypothesis_of(ws, hid) or {}).get("exposure") or [] if n not in names]
    return " or ".join(names) or "the exposure"


def _evidence(ws: Workspace, name: str) -> str:
    """The passage behind a proposed tier of ``name`` and the tier it suggests, or nothing: without
    a passage the researcher gets no hint. The suggestion confirms nothing; the answer does."""
    timeline = dataset_timeline(ws)
    claim = timeline.columns.get(name) if timeline else None
    record = in_force(ledger.records(ws), COLUMN_TIME, name)
    reading = record.time_reading if record is not None else None
    if reading is not None and reading.sentence:
        # a document of the run dates the column: its passage and the tier standing on it
        stands = (
            f"so {name} counts as {_tier(record.value)}"
            if record.status == "standing"
            else f"an independent reading of it gives {_tier(reading.tier)}, so {name} as "
            f"{_tier(record.value)} stays a proposal"
        )
        return f' On {name}, a document of this run says: "{reading.sentence}"; {stands}.'
    if claim is None or claim.status != "proposed" or claim.evidence is None:
        return ""
    return (
        f' On {name}, {claim.evidence.locator} says: "{claim.evidence.quote}". That passage '
        f"suggests {name} was {_tier(claim.value)}; only your answer confirms it."
    )


def _tier(value: Any) -> str:
    """A tier of the timeline as the time order it names."""
    return TIER_WORDS.get(str(value), str(value))


def proposals(ws: Workspace, listed: list[Ranked]) -> dict[str, tuple[str, str]]:
    """The order an agent proposed for each listed column, as the word of an answer, with the
    sentence it rests on (the passage, or the parts of the design agent): the order in force of
    the column is an agent's ``before`` or ``after``. A proposal confirms nothing; only the
    researcher's choice of it does."""
    held = ledger.records(ws)
    orders = {item.column for item in open_orders(ws)}
    found = {}
    for item in listed:
        record = in_force(held, COLUMN_TIME, item.column)
        if item.column in orders or record is None or record.by != "agent":
            continue
        if record.value in (BEFORE, AFTER):
            found[item.column] = (str(record.value), record.reason)
    return found


def _proposal_line(ws: Workspace, name: str, proposed: dict[str, tuple[str, str]]) -> str:
    """The design agent's proposal for ``name`` with its sentence; a proposal of the dataset stage
    shows with its passage (``_evidence``)."""
    if name not in proposed:
        return ""
    record = in_force(ledger.records(ws), COLUMN_TIME, name)
    if record is None or record.stage != ledger.STAGE:
        return ""
    word, why = proposed[name]
    return f' The design agent proposes {word}: "{why}"; only your answer confirms it.'


def _given_at(ctx: RunContext, earlier: EarlierAnswer | None) -> dict[str, Any]:
    """The answer an order settled in an earlier run was given at, when the record the Platform
    holds for this file says the researcher gave it at a gate and it decides this very order
    (``settled_answer``); empty otherwise, and the order is then written as the agent's, citing
    the earlier answer."""
    premise = next(
        (
            p
            for p in settled_orders(ctx)
            if earlier is not None and p.record_id == earlier.record_id
        ),
        None,
    )
    return settled_answer(premise) if premise is not None else {}


def _order_pair(ws: Workspace, item: Ranked) -> tuple[str, str]:
    """The exposure and the outcome that the line ``item`` asks about."""
    hypothesis = hypothesis_of(ws, item.hypotheses[0]) or {}
    return next(
        (e, o)
        for e, o in product(hypothesis["exposure"], hypothesis["outcome"])
        if order_key(e, o) == item.column
    )


def _order_row(ws: Workspace, item: Ranked, earlier: str = "") -> str:
    """The line that asks the order of one exposure and outcome, with what each word means."""
    exposure, outcome = _order_pair(ws, item)
    row = lines_words.line(
        "order_row",
        ws.ctx.language,
        column=item.column,
        outcome=outcome,
        exposure=exposure,
        hids=", ".join(item.hypotheses),
        before=BEFORE,
        after=AFTER,
        unknown=UNKNOWN,
    )
    return f"{row}{_evidence(ws, exposure)}{_evidence(ws, outcome)}{earlier}"


def headline_of(ws: Workspace, listed: list[Ranked]) -> str:
    """The first line of the question over ``listed``: what an earlier answer must have replied to
    for code to use it again."""
    orders = {item.column for item in open_orders(ws)}
    plain = [item for item in listed if item.column not in orders]
    headline = f"Could {_exposures(ws, plain)} have changed each of these columns?"
    if len(plain) != len(listed):
        headline = f"{ORDER_SENTENCE} {headline}" if plain else ORDER_SENTENCE
    return headline


def question_words(
    ws: Workspace,
    listed: list[Ranked],
    refusal: str = "",
    earlier: dict[str, str] | None = None,
    used: list[str] | None = None,
) -> str:
    """The one question over the listed columns, built by code from names only: it holds no
    estimate, p value or relation with an outcome. It is sealed: it states neither the
    dictionary's reading of a column nor the code default, so each answer is the researcher's
    own; the only hints are a proposed tier shown with its passage and an order the design agent
    proposed, shown with its sentence (``proposals``). ``refusal`` says why the last
    answer was refused. ``earlier`` holds, by column, the words that show the researcher's own
    earlier answer on the same file (``earlier.offered``). ``used`` lists the earlier answers
    used for columns this question does not ask. The decision kind fixes that it is a domain
    question."""
    kind = DECISION_KINDS["timing_label"]
    assert kind.domain, "only a domain decision is put to the researcher"
    rows = variables_of(ws)
    orders = {item.column for item in open_orders(ws)}
    plain = [item for item in listed if item.column not in orders]
    proposed = proposals(ws, listed)
    columns = []
    for item in listed:
        again = (earlier or {}).get(item.column, "")
        if item.column in orders:
            columns.append(_order_row(ws, item, again))
            continue
        meaning = (rows.get(item.column) or {}).get("meaning")
        columns.append(
            f"- {item.column}{f' ({meaning})' if meaning else ''}: a candidate for adjustment in "
            f"{', '.join(item.hypotheses)}.{_evidence(ws, item.column)}"
            f"{_proposal_line(ws, item.column, proposed)}{again}"
        )
    refused = f"Your last answer was refused: {refusal}.\n" if refusal else ""
    kept = (
        "\nYour earlier answers on this file, used for these columns and not asked again (send a "
        "column with a new word to change it):\n" + "\n".join(used)
        if used
        else ""
    )
    conflicts = ledger.order_conflicts(ws)
    kept += (
        "\nTwo answers of yours disagree, and your answer on the order stands (send the column "
        "with a new word to change it):\n"
        + "\n".join(
            f"- {c}: you called it a common cause of the pair ({role.id}), and you said its order "
            f"is {order.value}"
            for c, (role, order) in sorted(conflicts.items())
        )
        if conflicts
        else ""
    )
    headline = headline_of(ws, listed)
    intro = "The columns, ranked by their relation with the exposure:\n"
    if len(plain) != len(listed):
        intro = (
            "Each exposure and outcome whose order is open comes first, then the columns, ranked "
            "by their relation with the exposure:\n"
        )
    return "\n".join(
        [
            frame(
                headline,
                f"{refused}{intro}" + "\n".join(columns) + kept,
                "Answer from what you know of how and when each column was recorded: send each "
                f"column with one word, {BEFORE} (measured before the exposure), {AFTER} (the "
                f"exposure could have changed it) or {UNKNOWN}. A column you leave out reads "
                f"{UNKNOWN}.",
                "If you do not know: that is a fair answer; for each column you do not know, "
                f"code adds a comparison named {TIMING_FORK} and the column that moves only that "
                "column, and the plan says its timing is not confirmed. A column measured before "
                "the exposure is adjusted for; one that the exposure could have changed is not. "
                "Type your own words if that is easier, with no field to fill: each order they "
                "state is shown back to you in one line and recorded as yours when you confirm "
                "it; a column they do not speak of stays unanswered.",
                WHY,
            ),
            f"Idea: {IDEA}",
            f"Risk: {RISK}",
            f"Expert view: {kind.expert_view}",
        ]
    )


#: The same two choices whatever the columns: the agent's mark, the code default, shows in
#: neither.
OPTIONS = [
    AskOption(
        id=ANSWER,
        label=f"I answer column by column: each column with {BEFORE}, {AFTER} or {UNKNOWN}",
        description="Each column you name gets your word; a column you leave out reads unknown.",
    ),
    AskOption(
        id=DECLINE,
        label="I don't know any of them",
        description="Every column reads unknown and the code default stays for each.",
    ),
]


def options_for(proposed: dict[str, tuple[str, str]]) -> list[AskOption]:
    """The options of the question: when an agent proposed an order for a listed column, taking
    the proposals comes first, then ``OPTIONS``; at most three."""
    if not proposed:
        return list(OPTIONS)
    shown = ", ".join(f"{c} {w}" for c, (w, _) in proposed.items())
    accept = AskOption(
        id=ACCEPT_PROPOSED,
        label="I take the proposed orders, and answer the other columns column by column",
        description=f"Each proposed order becomes your answer ({shown}); a column you send with "
        "its own word keeps your word, and any other column left out reads unknown.",
    )
    return [accept, *OPTIONS]


#: The option, listed first in the question over columns the researcher already placed for another
#: exposure, that repeats each earlier word; a column sent with its own word keeps that word.
REPEAT = "same_as_before"


def _repeat_option(ctx: RunContext, repeat: dict[str, EarlierAnswer]) -> AskOption:
    """The pre-filled option that gives every column of ``repeat`` the word of the researcher's
    earlier answer, with the exposure it was given for."""
    said = {p.record.subject: ", ".join(p.exposure) for p in settled_orders(ctx)}
    shown = ", ".join(f"{c} {a.word}" for c, a in repeat.items())
    for_what = " or ".join(dict.fromkeys(said[c] for c in repeat if c in said))
    for_what = for_what or "another exposure"
    return AskOption(
        id=REPEAT,
        label=f"Same as I answered for {for_what}: {shown}",
        description="Each column takes your earlier word; a column you send with its own word "
        "keeps that word.",
    )


def _read(params: dict[str, Any], names: list[str]) -> tuple[dict[str, str], str]:
    """The word of every listed column in ``params`` and, when code cannot read them, the plain
    reason. A listed column left out reads ``unknown``."""
    strange = [c for c in params if c not in names]
    if strange:
        return {}, (
            f"{', '.join(map(str, strange))} is not a listed column; answer only {', '.join(names)}"
        )
    words = {c: _word(w) for c, w in params.items()}
    if bad := [c for c, w in words.items() if w not in WORDS]:
        return {}, f"the answer for {', '.join(bad)} is not one of {BEFORE}, {AFTER} or {UNKNOWN}"
    return {c: words.get(c, UNKNOWN) for c in names}, ""


class TypedReading(NamedTuple):
    """What a typed reply came to: the order read for each line with the words that state it,
    the lines the researcher said they cannot place with their words (both as the researcher
    confirmed them), and, when none of it was recorded, why the reply stays unread."""

    found: dict[str, tuple[str, str]]
    opened: dict[str, str]
    unread: str
    #: the order of a column that is on no listed line, as the researcher confirmed it: theirs
    #: too, with the words that state it
    other: dict[str, tuple[str, str]] = {}


def read_typed_reply(
    ctx: RunContext, ws: Workspace, listed: list[Ranked], text: str
) -> dict[str, tuple[str, str]]:
    """The word a researcher's typed reply states for each listed line and the words of the reply
    that state it (``read_typed``)."""
    return read_typed(ctx, ws, listed, text).found


def read_typed(ctx: RunContext, ws: Workspace, listed: list[Ranked], text: str) -> TypedReading:
    """The word a researcher's typed reply states for each listed line and the words of the reply
    that state it, as the researcher confirmed them: the engine's one reader of a researcher's
    words (``logos_engine.statements``) reads the orders, shows each back in one line, and keeps
    them only on the researcher's yes. Every line takes the order the reply states of its column,
    relative to the exposure; a line on the order of an exposure and its outcome takes what the
    reply states of the outcome. A column they say they cannot place, on the same yes, is theirs
    as ``unknown``. A reply that came to nothing recorded (no frame to read it against, nothing
    read, a reading not confirmed, or a call that fails) is flagged with its reason, never
    answered in the researcher's name; any other line stays unanswered."""
    empty = TypedReading({}, {}, "")
    frame = ledger.statement_frame(ws)
    if not text.strip() or not listed:
        return empty
    if frame is None:
        return TypedReading({}, {}, "there is no column list to read the reply against")
    # the question asks about the exposures of the listed lines only
    asked = {
        e for item in listed for h in item.hypotheses for e in hypothesis_of(ws, h)["exposure"]
    }
    frame = replace(frame, kinds=(COLUMN_TIME,), pairs=[p for p in frame.pairs if p[0] in asked])
    reading = statements.read(ctx, text, frame)
    confirmed, shown = statements.confirm(
        ctx,
        "timing-words",
        reading,
        frame,
        of_workspace(ws, frame.upstream(ws)),
    )
    said = {s.subject: s for s in confirmed}
    # the columns they said they cannot place were shown beside the lines they confirmed
    cannot = dict(shown.open) if confirmed else {}
    orders = {item.column for item in open_orders(ws)}
    found: dict[str, tuple[str, str]] = {}
    opened: dict[str, str] = {}
    on_lines: set[str] = set()
    for item in listed:
        name = _order_pair(ws, item)[1] if item.column in orders else item.column
        on_lines.add(name)
        if (s := said.get(name)) is not None:
            found[item.column] = (BEFORE if s.value == "before" else AFTER, s.quote)
        elif name in cannot:
            opened[item.column] = cannot[name]
    # every other line they confirmed is theirs as well: the echo showed it to them
    other = {
        name: (BEFORE if s.value == "before" else AFTER, s.quote)
        for name, s in said.items()
        if name not in on_lines and s.value in ("before", "after")
    }
    if found or opened or other:
        return TypedReading(found, opened, "", other)
    if not reading:
        why = "the reading found no order of a listed column in it"
    elif not confirmed:
        why = "what was read from it was not confirmed as yours"
    else:
        why = "what was confirmed from it places none of the listed columns"
    return TypedReading({}, {}, why)


def _ask(
    ctx: RunContext,
    ws: Workspace,
    listed: list[Ranked],
    carried: dict[str, EarlierAnswer] | None = None,
    repeat: dict[str, EarlierAnswer] | None = None,
    answers: list[str] | None = None,
) -> tuple[str, dict[str, str], str, str, set[str]]:
    """Who answered, the word of every listed column, what the researcher typed, the reason of a
    refusal that still stands, and the columns the researcher themselves said they cannot tell
    (``unknown`` sent for the column, or "I don't know any of them"): a column left out, one their
    typed words do not speak of, or one after a refused answer reads ``unknown`` too but is no
    answer of theirs. An answer that code cannot read is refused once with its reason and the
    question put again; then every column reads ``unknown``. ``carried`` holds the earlier answers
    used for columns not asked: the question shows them, and a word sent for one of them replaces
    it (the result then holds that column too)."""
    names = [item.column for item in listed]
    kept = carried or {}
    refusal = ""
    found = earlier_timing(ctx)
    repeat = repeat or {}
    earlier = {
        item.column: offered(
            ctx,
            answer,
            "Take the first option to keep it, or send this column with a new word."
            if item.column in repeat
            else OTHER_QUESTION,
        )
        for item in listed
        if (answer := found.get(item.column)) is not None
    }
    # one question for each exposure: its own key, so a second batch is no repeat of the first
    key = "timing"
    if repeat:
        key += ":" + _exposures(ws, listed)
    used = [
        f"- {c}: {a.word}, your answer {where_answered(ctx, a)}" for c, a in sorted(kept.items())
    ]
    proposed = proposals(ws, listed)
    for _ in range(REASKS + 1):
        # The lock waits for this question, so the limit on an agent's own questions never applies.
        # sealed: the recommendation (I don't know any, as in an auto run) stays hidden; each
        # label is compared afterwards with the agent's mark, the code default for the column
        options = options_for(proposed)
        if repeat:
            options = [_repeat_option(ctx, repeat), *options]
        ask = Ask(
            header="Timing",
            action=CONFIRM_TIMING.name,
            text=question_words(ws, listed, refusal, earlier, used),
            options=tuple(options),
            recommended=DECLINE,
            why=WHY,
            sealed=True,
        )
        answer = ask_researcher(ctx, key, lambda _, ask=ask: ask, ("timing",))
        if answers is not None and answer.by == "researcher":
            answers.append(answer.ref(key))
        if answer.by != "researcher":
            return answer.by, {}, "", "", set()
        if answer.option_id == REPEAT and repeat:
            words, refusal = _read(answer.params, [*names, *kept])
            if refusal:
                continue
            # the researcher's own word for a column wins over the earlier word they repeat
            own = {c: w for c, w in words.items() if c in answer.params}
            taken = {c: _word(a.word) for c, a in repeat.items() if c not in own}
            said = {c for c, w in own.items() if w == UNKNOWN}
            return "researcher", {c: words[c] for c in names} | taken | own, "", "", said
        if answer.option_id == ACCEPT_PROPOSED and proposed:
            words, refusal = _read(answer.params, [*names, *kept])
            if refusal:
                continue
            # the researcher's own word for a column wins over the proposal they took
            own = {c: w for c, w in words.items() if c in answer.params}
            taken = {c: w for c, (w, _) in proposed.items() if c not in own}
            said = {c for c, w in own.items() if w == UNKNOWN}
            return "researcher", {c: words[c] for c in names} | taken | own, "", "", said
        if answer.option_id != ANSWER:
            # typed words about the orders are read column by column, never collapsed to unknown
            text = answer.text.strip()
            typed = read_typed(ctx, ws, listed, text)
            read = typed.found
            if read or typed.opened or typed.other:
                held = {
                    **typed.other,
                    **read,
                    **{c: (UNKNOWN, q) for c, q in typed.opened.items()},
                }
                ws.put(TYPED, {**(ws.get(TYPED) or {}), **held}, Actor.code)
            words = {c: read[c][0] if c in read else UNKNOWN for c in names}
            declined = answer.option_id == DECLINE
            said = {c for c in names if words[c] == UNKNOWN} if declined else set()
            # a column they said they cannot place is their word, with the words they typed
            said |= set(typed.opened)
            return "researcher", words, text, typed.unread, said
        words, refusal = _read(answer.params, [*names, *kept])
        if not refusal:
            # a carried column the researcher did not name keeps their earlier answer
            words = {c: w for c, w in words.items() if c in names or c in answer.params}
            said = {c for c in answer.params if words.get(c) == UNKNOWN}
            return "researcher", words, "", "", said
    return "researcher", dict.fromkeys(names, UNKNOWN), "", refusal, set()


def _drop(ws: Workspace, hid: str, names: list[str]) -> None:
    """Take ``names`` out of the planned set of ``hid``: the program, the default the screen chose
    and, for a causal claim, the adjustment set of its diagram."""
    gone = set(names)
    program = dict(mapping(ws, "programs")[hid])
    program["covariates"] = [c for c in program.get("covariates") or [] if c not in gone]
    put(ws, "programs", {**mapping(ws, "programs"), hid: program})
    put(
        ws,
        "hypotheses",
        [
            {**h, "covariates": [c for c in h.get("covariates") or [] if c not in gone]}
            if h["id"] == hid
            else h
            for h in ws.get("hypotheses") or []
        ],
        Actor.code,
    )
    record = covariates.record_of(ws, hid)
    if record:
        record["chosen"] = [c for c in record.get("chosen") or [] if c not in gone]
        record["removed_by_researcher"] = [*(record.get("removed_by_researcher") or []), *names]
        put(ws, covariates.DEFAULTS, {**mapping(ws, covariates.DEFAULTS), hid: record}, Actor.code)
    dag = mapping(ws, "dags").get(hid)
    hypothesis = hypothesis_of(ws, hid)
    if dag is not None and hypothesis is not None:
        dag = {**dag, "adjustment_set": [c for c in dag["adjustment_set"] if c not in gone]}
        exposure, outcome = _variables_of_claim(ws, hid, hypothesis)
        dag["limitations"] = limitations(ws, hid, dag, exposure, outcome)
        put(ws, "dags", {**mapping(ws, "dags"), hid: dag})


def _in_set(ws: Workspace, hid: str, name: str) -> bool:
    """Whether the plan of ``hid`` adjusts for ``name`` before the answer: the program as it
    stands."""
    return name in planned_set(ws, hid)


def _take_in(ws: Workspace, hid: str, name: str) -> None:
    """Add ``name`` to the planned set of ``hid``: the program, the hypothesis and the default the
    screen chose. A causal claim with a diagram never comes here: its diagram has no node for the
    column, and code does not invent one."""
    program = dict(mapping(ws, "programs")[hid])
    program["covariates"] = [*(program.get("covariates") or []), name]
    put(ws, "programs", {**mapping(ws, "programs"), hid: program})
    put(
        ws,
        "hypotheses",
        [
            {**h, "covariates": [*(h.get("covariates") or []), name]} if h["id"] == hid else h
            for h in ws.get("hypotheses") or []
        ],
        Actor.code,
    )
    record = covariates.record_of(ws, hid)
    if record:
        record["chosen"] = [*(record.get("chosen") or []), name]
        record["added_by_researcher"] = [*(record.get("added_by_researcher") or []), name]
        put(ws, covariates.DEFAULTS, {**mapping(ws, covariates.DEFAULTS), hid: record}, Actor.code)


def _line(
    kind: str, column: str, hypotheses: list[str], decision: str, reason: str
) -> dict[str, Any]:
    return {
        "kind": kind,
        "column": column,
        "hypotheses": hypotheses,
        "decision": decision,
        "reason": reason,
        "reopen": REOPEN,
    }


def _under_bar_lines(ws: Workspace) -> list[dict[str, Any]]:
    """One line per hypothesis for the columns code kept as labelled without asking, because no
    agent judgment or premise ties them to both ends (the screen's measured relation with the
    exposure is shown as evidence), or because the column could not be tested."""
    lines = []
    for hid in adjusting_ids(ws):
        impact, untested = impact_of(ws, hid), untested_columns(ws, hid)
        unscreened = unscreened_columns(ws, hid)
        names = [
            n
            for n in candidates_of(ws, hid)
            if n not in impact and n not in untested and n not in unscreened
        ]
        kept = LEFT_OUT
        if untested:
            lines.append(
                _line(
                    "untested",
                    _listed(list(untested)),
                    [hid],
                    f"{kept}: {_listed(list(untested))}.",
                    "The screen of these columns could not run "
                    f"({'; '.join(dict.fromkeys(untested.values()))}), so whether they relate to "
                    "the exposure is not known, and the claim stays an association.",
                )
                | {"names": list(untested)}
            )
        if unscreened:
            why = "; ".join(f"{name}: {reason}" for name, reason in unscreened.items())
            lines.append(
                _line(
                    "not_tested",
                    _listed(list(unscreened)),
                    [hid],
                    f"{kept}: {_listed(list(unscreened))}.",
                    f"These columns could not be tested ({why}), so whether they relate to the "
                    "exposure is not known.",
                )
                | {"names": list(unscreened)}
            )
        if names:
            seen = p_values(ws, hid)
            measured = "; ".join(f"{n} p = {seen[n]:.3g}" for n in names if n in seen)
            lines.append(
                _line(
                    "under_bar",
                    _listed(names),
                    [hid],
                    f"{kept}: {_listed(names)}.",
                    "No judgment of the columns' role and no premise ties them to both the "
                    "exposure and the outcome, so their timing was not asked."
                    + (
                        f" The screen measured their relation with the exposure: {measured}."
                        if measured
                        else ""
                    ),
                )
                | {"names": list(names)}
            )
    return lines


def _carried(ctx: RunContext, ws: Workspace, listed: list[Ranked]) -> dict[str, EarlierAnswer]:
    """The researcher's earlier answers on this file that this run can use, column by column,
    keyed by the line of the question. An order the researcher stated in this run wins over one
    of an earlier run, which is then not used: an earlier stage's tier is given and never listed,
    so what reaches here is this stage's own answer kept across a redo.
    Else the order they settled against the same exposures as this column's hypotheses, whatever
    question it answered; the order of an exposure and its outcome is the outcome's order against
    that exposure. Nothing is matched on the words of a question. A column with none is asked: a
    changed exposure or a column never asked is the researcher's to answer."""
    settled = settled_orders(ctx)
    orders = {item.column for item in open_orders(ws)}
    found = {}
    records = ledger.records(ws)
    for item in listed:
        if item.column in orders:
            exposure, name = _order_pair(ws, item)
            exposures = [[exposure]]
        else:
            name = item.column
            exposures = [
                list((hypothesis_of(ws, hid) or {}).get("exposure") or [])
                for hid in item.hypotheses
            ]
        current = in_force(records, COLUMN_TIME, name)
        own = current is not None and current.by == "researcher" and carried_from(current) is None
        answer = None if own else settled_for(settled, name, exposures)
        if answer is not None and _word(answer.word) in WORDS:
            found[item.column] = answer
    return found


def carry_timing(ctx: RunContext, ws: Workspace) -> bool:
    """Record the timing from the researcher's earlier answers when they cover every listed
    column, and ask nothing otherwise; True when it was recorded."""
    return bool(_record(ctx, None, ws, only_carried=True).get("carried"))


def _record(
    ctx: RunContext,
    args: TimingArgs | None,
    ws: Workspace | None = None,
    *,
    only_carried: bool = False,
) -> dict[str, Any]:
    """``_settle`` with no researcher answer running until the researcher gives one, and none
    left running when it ends."""
    token = current_answer_ref.set("")
    try:
        return _settle(ctx, args, ws, only_carried=only_carried)
    finally:
        current_answer_ref.reset(token)


def _settle(
    ctx: RunContext,
    args: TimingArgs | None,
    ws: Workspace | None = None,
    *,
    only_carried: bool = False,
) -> dict[str, Any]:
    """Settle the timing question: from the researcher's earlier answers when they answer it whole
    on this file, else by asking. ``only_carried`` never asks: without such answers it changes
    nothing."""
    ws = ws if ws is not None else current_workspace()
    held = ws.get(KEY)
    if held is not None and (only_carried or not held.get("carried")):
        return refuse("the timing is recorded already")
    # a timing taken from earlier answers is asked again when the agent calls: the researcher
    # wants to change it
    again = held is not None
    if missing := [h["id"] for h in hypotheses_of(ws) if h["id"] not in mapping(ws, "programs")]:
        return refuse(f"set the program of {', '.join(missing)} first; the question names its set")
    # a family changed after the answer would leave a related column that was never asked
    every = open_orders(ws)
    unplaced = cannot_place_orders(ws)
    orders = [item for item in every if item.column not in unplaced]
    if not adjusting_ids(ws) and not every and not ranked_columns(ws):
        if only_carried:
            return {"ok": True, "carried": False}
        put(
            ws,
            KEY,
            {"status": NOT_CONFIRMED, "reason": "no hypothesis adjusts for covariates"},
            Actor.code,
        )
        return {"ok": True, "status": NOT_CONFIRMED}
    order_names = {item.column for item in orders}
    ranked = ranked_columns(ws)
    # a column a rival explanation names is asked too: only the researcher can place it, unless
    # they said they cannot
    held_records = ledger.records(ws)
    named = {
        column: hids
        for column, hids in _rival_columns(ws).items()
        if column not in {item.column for item in ranked}
        and not answered_cannot_tell(held_records, column)
    }
    ranked += [Ranked(column, 0.0, hids) for column, hids in named.items()]
    budget = limits_of(ws).max_questions
    lines = _under_bar_lines(ws)
    answers: dict[str, dict[str, str]] = {}
    removed: dict[str, list[str]] = {}
    added: dict[str, list[str]] = {}
    by_researcher = False

    def keep(item: Ranked, kind: str, why: str, **flag: str) -> None:
        lines.append(_line(kind, item.column, item.hypotheses, "", why) | flag)

    def held_open(item: Ranked, why: str) -> dict[str, Any]:
        decision = (
            f"Held the claim at an association at most: the order {item.column} is not confirmed."
        )
        return _line("order", item.column, item.hypotheses, decision, why)

    lines += [
        held_open(item, "The researcher said earlier that they cannot place it.")
        for item in every
        if item.column in unplaced
    ]

    # An order and a column that a verdict can flip on are always listed; the budget bounds the
    # other columns.
    owed = {name for hid in adjusting_ids(ws) for name in unconfirmed_columns(ws, hid)}
    owed |= order_names | set(named)
    listed: list[Ranked] = []
    others = 0
    for item in ranked:
        if item.column not in owed:
            if others >= budget:
                continue
            others += 1
        listed.append(item)
    asked = [item.column for item in listed]
    carried = {} if again else _carried(ctx, ws, listed)
    # A light run asks only what is owed: a column the researcher already placed in an earlier
    # stage is not asked again (an order settled against another exposure is), and nothing new
    # is recorded for it.
    covered = (
        {c: a for c, a in earlier_timing(ctx).items() if c not in carried and c not in order_names}
        if asks_only_owed(ctx) and not again
        else {}
    )
    # a listed column the researcher placed for another exposure is asked once, in one question
    # for each exposure, with their earlier word offered; it is not taken as their word unasked
    repeats = {i.column: covered.pop(i.column) for i in listed if i.column in covered}
    asked = [c for c in asked if c not in covered]
    # only the columns without an earlier answer of the researcher are put to them
    rest = [item for item in listed if item.column not in carried and item.column not in covered]
    if only_carried and (not carried or rest):
        return {"ok": True, "carried": False}
    batches: list[tuple[list[Ranked], dict[str, EarlierAnswer]]] = []
    if plain := [item for item in rest if item.column not in repeats]:
        batches.append((plain, {}))
    for group in dict.fromkeys(_exposures(ws, [i]) for i in rest if i.column in repeats):
        items = [i for i in rest if i.column in repeats and _exposures(ws, [i]) == group]
        batches.append((items, {i.column: repeats[i.column] for i in items}))
    by, words, text, refusal, unsure = ("researcher" if carried else "agent"), {}, "", "", set()
    by_column: dict[str, str] = {}
    given: list[str] = []
    try:
        for index, (items, repeat) in enumerate(batches):
            who, said_words, said_text, why_not, said_unsure = _ask(
                ctx, ws, items, carried if index == 0 else None, repeat, given
            )
            if index == 0:
                by, text, refusal = who, said_text, why_not
            words |= said_words
            unsure |= said_unsure
            by_column |= {i.column: who for i in items}
            if who != "researcher":
                for i in items:
                    if i.column in repeats:
                        ws.note_decided(
                            f"{i.column}: nobody answered when it was recorded relative to "
                            f"{_exposures(ws, [i])}, so its timing is unconfirmed and the plan "
                            "adds it to the comparison of columns of unknown timing; your "
                            "earlier answer for another exposure is not taken for this one. "
                            "To reverse: answer the timing question for it."
                        )
    except QuestionRefused as exc:
        return refuse(str(exc))
    # what follows records their answer as theirs, and only while that answer is the one given
    current_answer_ref.set(given[0] if given else "")
    # a carried column the researcher answered again in this question takes the new word
    carried = {c: a for c, a in carried.items() if c not in words}
    answered_now = "researcher" in by_column.values()
    whose = {item.column: by_column.get(item.column, by) for item in listed} | dict.fromkeys(
        carried, "researcher"
    )
    words = {c: _word(a.word) for c, a in carried.items()} | words
    # an earlier answer of "unknown" was the researcher's own: they could not tell then either
    unsure |= {c for c, a in carried.items() if _word(a.word) == UNKNOWN}
    unread = f"the answer could not be read ({refusal})" if refusal else ""
    typed_words = ws.get(TYPED) or {}

    def not_said(column: str) -> str:
        """The reason line of a column that has no order of the researcher's, from what happened
        to what they typed: it is never put as their not saying when the reply was typed."""
        said = typed_words.get(column)
        if said is not None and said[0] == UNKNOWN:
            return f'The researcher said they cannot place it: "{said[1]}"'
        if text and refusal:
            return f"The typed reply was not read into an order for it ({refusal}): {text}"
        if text:
            return f"The typed reply states no order for it: {text}"
        return f"The researcher did not say: {unread or 'the researcher did not know'}"

    for item in orders:
        if whose[item.column] != "researcher":
            answers[item.column] = {"by": by, "choice": "no_researcher"}
            why = "No researcher answered the question."
        else:
            by_researcher = True
            word = words[item.column]
            answers[item.column] = {"by": "researcher", "choice": word}
            if word == AFTER:
                # the outcome came after the exposure: the record of the outcome's order says it
                ref = carried.get(item.column)
                ledger.researcher_order(
                    ws,
                    _order_pair(ws, item)[1],
                    AFTER,
                    refs=[carried_ref(ref.run_id, ref.record_id)] if ref is not None else [],
                    **_given_at(ctx, ref),
                )
                continue
            why = (
                "The researcher said the outcome came before the exposure."
                if word == BEFORE
                else not_said(item.column)
            )
            if word == UNKNOWN and item.column in unsure and item.column not in carried:
                # their "cannot tell" is on record, so a later round does not ask it again
                ledger.researcher_order(ws, _order_pair(ws, item)[1], UNKNOWN)
        lines.append(
            held_open(item, why)
            | (
                {"unread": refusal}
                if text and refusal and answers[item.column]["choice"] == UNKNOWN
                else {}
            )
        )
    for item in ranked:
        if item.column in order_names or item.column in covered:
            continue
        if item.column not in asked:
            keep(
                item,
                "over_limit",
                f"The question lists at most {budget} columns besides those a verdict can flip "
                "on, and this one ranked lower.",
            )
            continue
        if whose[item.column] != "researcher":
            answers[item.column] = {"by": whose[item.column], "choice": "no_researcher"}
            keep(item, "no_answer", "No researcher answered the question.")
            continue
        by_researcher = True
        word = words[item.column]
        if word == UNKNOWN:
            said = "" if item.column in carried else text
            answers[item.column] = {
                "by": "researcher",
                "choice": "unknown",
                "text": said,
                # the typed reply came to no answer for it: flagged, with why, never "did not say"
                **({"unread": refusal} if said and refusal else {}),
            }
            keep(
                item,
                "unknown",
                "The researcher did not say: in their earlier answer"
                if item.column in carried
                else not_said(item.column),
                **({"unread": refusal} if said and refusal else {}),
            )
            continue
        if item.column in named:
            # the design is built again from the recorded order, which decides the adjustment
            choice = "agree" if word == BEFORE else ALTERNATIVE
            answers[item.column] = {"by": "researcher", "choice": choice}
            continue
        inside = {hid: _in_set(ws, hid, item.column) for hid in item.hypotheses}
        agreed = all(held == (word == BEFORE) for held in inside.values())
        answers[item.column] = {"by": "researcher", "choice": "agree" if agreed else ALTERNATIVE}
        for hid in item.hypotheses:
            if word == AFTER:
                if held_in_plan(ws, hid, item.column):
                    _drop(ws, hid, [item.column])
                    removed.setdefault(hid, []).append(item.column)
            elif inside[hid] or _causal_with_diagram(ws, hid):
                pass  # the diagram decides the set of a causal claim; code adds no node to it
            elif item.column not in planned_set(ws, hid):
                _take_in(ws, hid, item.column)
                added.setdefault(hid, []).append(item.column)
    put(
        ws,
        KEY,
        {
            "status": RESEARCHER if by_researcher else NOT_CONFIRMED,
            "reason": "" if by_researcher else "no researcher answered the question",
            "asked": asked,
            "answers": answers,
            "removed": removed,
            "added": added,
            "decided_by_code": lines,
            # the columns whose word is the researcher's earlier answer, not asked in this run
            **({"carried": sorted(carried)} if carried else {}),
        },
        # the researcher's record only when they answered in this run; earlier answers used
        # again are recorded by code, with where each was given
        Actor.user if answered_now else Actor.code,
        **({"answer_ref": given[0]} if answered_now and given else {}),
    )
    premises = {p.record_id for p in settled_orders(ctx)}
    for item in ranked:
        if (
            item.column not in order_names
            and item.column not in covered
            and whose.get(item.column) == "researcher"
        ):
            current = researcher_answer(ledger.records(ws), COLUMN_TIME, item.column)
            word = words.get(item.column, "")
            if word == UNKNOWN and item.column not in unsure:
                continue  # a column they did not answer stays unanswered
            if current is not None and current.value == ledger.TIER_OF_WORD.get(word, word):
                continue  # the researcher's record says it already
            answer = carried.get(item.column)
            # an order settled in an earlier run cites it, so it is never settled anew here
            refs = (
                [carried_ref(answer.run_id, answer.record_id)]
                if answer is not None and answer.record_id in premises
                else []
            )
            typed = (ws.get(TYPED) or {}).get(item.column)
            # a word read from typed words carries them, so the researcher sees what was read
            reason = (
                f'read from the researcher\'s typed reply, which says "{typed[1]}"'
                if typed is not None and item.column not in carried
                else ""
            )
            ledger.researcher_order(
                ws,
                item.column,
                words.get(item.column, ""),
                reason=reason,
                refs=refs,
                **_given_at(ctx, answer if refs else None),
            )
    # a confirmed line for a column that was not on the question is the researcher's order too
    for column, (word, quote) in (ws.get(TYPED) or {}).items():
        current = researcher_answer(ledger.records(ws), COLUMN_TIME, column)
        if (
            column in asked
            or column in order_names
            or word not in (BEFORE, AFTER)
            or (current is not None and current.value == ledger.TIER_OF_WORD.get(word, word))
        ):
            continue
        reason = f'read from the researcher\'s typed reply, which says "{quote}"'
        ledger.researcher_order(ws, column, word, reason=reason)
    # A diagram written before the answer still says the order is not shown.
    for hid in dict.fromkeys(h for item in orders for h in item.hypotheses):
        dag, hypothesis = mapping(ws, "dags").get(hid), hypothesis_of(ws, hid)
        if dag is not None and hypothesis is not None:
            exposure, outcome = _variables_of_claim(ws, hid, hypothesis)
            dag = {**dag, "limitations": limitations(ws, hid, dag, exposure, outcome)}
            put(ws, "dags", {**mapping(ws, "dags"), hid: dag})
    _rebuild_workbench(ctx, ws)
    return {
        "ok": True,
        "status": RESEARCHER if by_researcher else NOT_CONFIRMED,
        **({"carried": sorted(carried)} if carried else {}),
        # what the researcher said of each column and what it changed in the designs, so a later
        # choice of the agent rests on the answer, not on a guess of it
        "answers": {c: words[c] for c in asked if whose.get(c) == "researcher" and c in words},
        **({"added": added} if added else {}),
        **({"removed": removed} if removed else {}),
        # what the designs as they now stand are likely to conclude, on the exploration rows
        **({"outlook": seen} if (seen := outlook.lines(ws)) else {}),
    }


def _rival_columns(ws: Workspace) -> dict[str, list[str]]:
    """The columns of the confounder rivals that only the order with the exposure keeps out of
    the adjustment."""
    from logos_experiment_design.workbench import build

    return build.rival_columns_awaiting_timing(ws)


def _rebuild_workbench(ctx: RunContext, ws: Workspace) -> None:
    """Code builds every design again once the timing is recorded, so the program, its golden
    output and the first answer adjust for the columns the researcher placed before the
    exposure."""
    from logos_experiment_design.workbench import build
    from logos_experiment_design.workbench import state as workbench

    build.rebuild_after_timing(ctx, ws)
    workbench.drop_gaps(ws, workbench.TIMING_NOT_ASKED)


def timing_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "confirm_timing",
                "Ask the researcher, in one question over the columns, whether the exposure "
                "could have changed each of the few columns whose timing matters, and record "
                "the reply. You pass no text: your own reading is never the reply. Call it once, "
                "before run_diagnosis and lock_plan. "
                "On a snapshot with a timeline it is refused while a program's family does not "
                "adjust and its exposure relates to a column the timeline does not place, unless "
                "no family that adjusts fits. "
                "An answer that the exposure could have changed a column takes it out of the "
                "planned set, and an answer that it did not adds a column that was left out, "
                "except on a causal claim with a diagram, where the diagram decides the set; a "
                "not-knowing, an auto answer and a column over the question's limit leave the "
                "timing unconfirmed, and code adds a comparison fork for it and lists the "
                "decision in the plan. On a snapshot with a timeline it also asks the order of "
                "each exposure and outcome the timeline leaves open; an order nobody confirms "
                "holds the claim at an association. A recorded answer binds the diagram: code "
                "draws it again from the answers on record when the design is rebuilt, and a "
                "diagram that still draws, directly or through other nodes, a column the exposure "
                "could have changed as a cause of the exposure, or the exposure as a cause of a "
                "column placed before it, is a gap the plan states.",
                TimingArgs,
                _record,
                mutates=True,
            ),
            CONFIRM_TIMING.name,
        )
    ]
