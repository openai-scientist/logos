"""The answers that only confirm what the stage suggests: that a word read as missing means no
answer in a column, that a key column means what its row says, that ordered labels take the numbers
proposed for them. Code asks them on cards of a few lines instead of one question each, and records
every answer with the sha256 of the primary file, so a later run of the project on the same file
reuses it and a run on another file asks again.

One more answer is asked on its own question: whether the labels of a column have the order a model
proposed. The order is only a proposal, and code asks it when it would change how far a pair can
carry a claim: read as ordinal levels, the pair may reach a ceiling that nominal labels cannot.

When each column was recorded relative to the exposure is asked on one grouped card after the
stage dated the columns from the documentation (``ask_timing``): the proposed tiers grouped as
before, at the same time, after and unknown, each with the passage it rests on, the outcome and
the exposure first. The researcher accepts them all at once and types only the exceptions, never
one column at a time. An answer is theirs: the tier in force becomes their confirmed record."""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import Any

from logos_contract.actions import Presence
from logos_contract.artifacts import PRIOR_CONFIRMATIONS_PARAM
from logos_contract.handoff_dataset import (
    TIME_TIERS,
    Claim,
    Confirmation,
    MeasurementTiming,
    Timeline,
)
from logos_contract.handoff_decisions import COLUMN_TIME
from logos_engine import typed_words
from logos_engine.answering import under_answer
from logos_engine.ask_text import with_background
from logos_engine.context import AskOption, RunContext
from logos_engine.harness import Actor, Workspace, owed, requests
from logos_engine.harness.loop import wait_for_derived
from logos_engine.harness.permissions import policy_for
from logos_engine.i18n import add_words

from logos_dataset import derived, ledger, orders, outcome_floor, screen, time_reading, words
from logos_dataset.data.pair_fitness import pair_fitness, pairs_of
from logos_dataset.workspace import (
    CODE_KEEP,
    CODE_KIND,
    CODE_MISSING,
    NAMED_SUSPECT_CODES,
    PRIMARY,
    agent_question,
    agent_words,
    anomalies_of,
    code_answers,
    dictionary_of,
    explored_columns,
    limits_of,
    put,
    scope_columns,
    short_list,
    sources_of,
)

OBJECT = "confirmations"
HEADER = "Confirm"
#: The actions that name the questions code puts to the researcher here, in any language.
READINGS_ACTION = "dataset.confirm_readings"
ORDER_ACTION = "dataset.confirm_order"
FLOOR_ACTION = "dataset.confirm_floor"
CODES_ACTION = "dataset.confirm_codes"
TIME_ACTION = "dataset.confirm_timing"
KEEP_ALL = "keep_all"
ONE_BY_ONE = "one_by_one"
#: The option of a codes question that confirms nothing: the doubt stays open, as when the
#: researcher is away, and the analyses are run both ways.
CODE_UNKNOWN = "unknown"
#: The kind of the answer about the order of a column's labels, and the options of its question.
ORDER_KIND = "column_order"
ORDER_HEADER = "Order"
FLOOR_HEADER = "Zeros"
ORDER_YES = "order_yes"
ORDER_NO = "order_no"
#: The workspace object that keeps the order a model sent for a column when it described it:
#: ``{column: labels lowest first}``.
ORDER_PROPOSALS = "order_proposals"
#: A card is put whenever this many agree-only suggestions wait, so a lone reading is not asked by
#: its own tool; a tool asks again only for a reading the researcher put aside with One by one.
GROUP_MIN = 1
#: The lines of one card: more go on the next card, so no card is a long list.
MAX_LINES = 4
#: The kind of the grouped answer about when each column was recorded, and its options; the
#: engine adds the option to type the exceptions.
TIME_KIND = "column_time"
TIME_HEADER = "Timing"
MEASUREMENT_TIMING = "measurement_timing"
TIME_ACCEPT = "time_accept_all"
TIME_LEAVE = "time_leave"
#: The prefix of the options that say the order of the outcome against the exposure: ``after``,
#: ``before`` or ``unknown``.
TIME_SAY = "time_say_"
#: The groups of the card, earliest first, and the words an exception may give.
TIME_WORDS = (*TIME_TIERS, "unknown")
_TIME_GROUPS = {
    "before": "Recorded before the exposure",
    "concurrent": "Recorded at the same time as the exposure",
    "after": "Recorded after the exposure (the exposure could have changed it)",
    "unknown": "Not known from the documentation",
}
#: The characters of a passage the card shows.
_QUOTE_CHARS = 100


def _sha(ws: Workspace) -> str:
    return next((s["sha256"] for s in sources_of(ws) if s["id"] == PRIMARY), "")


def word_items(found: list[tuple[dict[str, Any], list[str]]]) -> list[dict[str, Any]]:
    """The suggestions for words read as missing: each word with its columns that have no answer
    (``words.open_words``)."""
    items: list[dict[str, Any]] = []
    for anomaly, columns in found:
        word = anomaly["levels"][0]
        items += [
            {
                "kind": "na_word",
                "column": c,
                "answer": {"word": word, "answer": "missing"},
                "line": f"{c}: the word {word!r} means no answer, and its cells stay empty",
            }
            for c in columns
        ]
    return items


def key_items(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The suggestions for key columns whose meaning a model wrote and the researcher has not
    confirmed, from dictionary rows."""
    found = []
    for row in rows:
        meaning = (row.get("meaning") or "").strip()
        if (
            row.get("role") == "key"
            and meaning
            and row.get("source_marks", {}).get("meaning") == "model"
            and not row.get("key_confirmed")
            and not row.get("key_assumed")
        ):
            found.append(
                {
                    "kind": "key_meaning",
                    "column": row["column"],
                    "answer": {"meaning": meaning},
                    "line": f"{row['column']} is a key that means: {meaning}",
                }
            )
    return found


def pending(ws: Workspace) -> list[dict[str, Any]]:
    """Every suggestion still waiting for the researcher's yes: kind, column, the answer a yes
    gives and the line the card shows."""
    found: list[dict[str, Any]] = word_items(words.open_words(ws))
    found += key_items(dictionary_of(ws))
    for column, entry in orders.encodings(ws).items():
        if entry["status"] == "proposed":
            labels = [{"label": x["label"], "value": x["value"]} for x in entry["labels"]]
            coded = ", ".join(f"{x['label']} = {x['value']:g}" for x in labels)
            found.append(
                {
                    "kind": "order_coding",
                    "column": column,
                    "answer": {"labels": labels},
                    "line": f"{column} reads its labels as numbers: {coded}",
                }
            )
    return found


def recorded(ws: Workspace) -> dict[str, Any]:
    return ws.get(OBJECT) or {"answers": [], "asked": []}


def _key(item: dict[str, Any]) -> str:
    return f"{item['kind']}:{item['column']}"


def _by(answer: Any | None) -> tuple[Actor, dict[str, Any]]:
    """The writer of what a confirmation applies: the researcher, with the answer given now, or
    code when it applies an answer an earlier run gave (no record the Platform keeps says the
    researcher gave it at a gate, so it is not their answer now)."""
    return (Actor.user, {"answer": answer}) if answer is not None else (Actor.code, {})


def _apply(ws: Workspace, item: dict[str, Any], answer: Any | None = None) -> None:
    """What the researcher's yes does, the same as the tool that asks it alone. An answer applied
    with no answer of theirs now is one an earlier run gave: its mark says so."""
    who, given = _by(answer)
    mark = "researcher" if answer is not None else ledger.EARLIER_RUN_MARK
    if item["kind"] == "na_word":
        held = next(
            (
                a
                for a, cols in words.open_words(ws)
                if a["levels"] == [item["answer"]["word"]] and item["column"] in cols
            ),
            None,
        )
        if held is not None:
            words.close_columns(ws, held, [item["column"]], confirmed=True, actor=who, **given)
    elif item["kind"] == "key_meaning":
        rows = []
        for row in dictionary_of(ws):
            if row["column"] == item["column"]:
                row = {
                    **row,
                    "meaning": item["answer"]["meaning"],
                    "key_confirmed": True,
                    "source_marks": {**row["source_marks"], "meaning": mark},
                }
            rows.append(row)
        put(ws, "dictionary", rows, who, **given)
    elif item["kind"] == TIME_KIND:
        # one grouped answer: every tier on the card, the researcher's exceptions included
        tiers, edited = item["answer"]["tiers"], set(item["answer"].get("edited") or [])
        rows = []
        for row in dictionary_of(ws):
            tier = tiers.get(row["column"])
            if tier is not None:
                marks = {**(row.get("source_marks") or {}), "time_axis": mark}
                row = {**row, "time_axis": tier, "source_marks": marks}
                if row["column"] in edited:
                    row.pop("time_claim", None)  # the passage shown backed another tier
            rows.append(row)
        put(ws, "dictionary", rows, who, **given)
    else:
        orders.confirm(ws, item["column"])


def _record(
    ws: Workspace, items: list[dict[str, Any]], at: str, earlier: bool, answer: Any | None = None
) -> None:
    who, given = _by(answer)
    held = recorded(ws)
    sha = _sha(ws)
    new = [
        Confirmation(
            kind=i["kind"],
            column=i["column"],
            answer=i["answer"],
            sha256=sha,
            at=i.get("at") or at,
            earlier=earlier,
            from_run_id=i.get("from_run_id") if earlier else None,
        ).model_dump(mode="json")
        for i in items
    ]
    put(ws, OBJECT, {**held, "answers": [*held["answers"], *new]}, who, **given)


def _prior(ctx: Any, ws: Workspace) -> dict[str, dict[str, Any]]:
    """The earlier run's answers given on this same file, by kind and column."""
    sha = _sha(ws)
    found = {}
    for raw in (getattr(ctx, "params", None) or {}).get(PRIOR_CONFIRMATIONS_PARAM) or []:
        given = Confirmation.model_validate(raw)
        if sha and given.sha256 == sha:
            found[f"{given.kind}:{given.column}"] = given.model_dump(mode="json")
    return found


def _reusable(item: dict[str, Any], given: dict[str, Any] | None) -> dict[str, Any] | None:
    """The suggestion as the earlier answer settles it, or None when that answer does not. A key
    keeps the meaning the researcher confirmed, and a column the time they confirmed, whatever a
    model wrote this time; any other answer counts only when it says the same."""
    if given is None:
        return None
    if item["kind"] in ("key_meaning", TIME_KIND):
        return {**item, "answer": given["answer"], "at": given["at"], **_from(given)}
    return (
        {**item, "at": given["at"], **_from(given)} if given["answer"] == item["answer"] else None
    )


def _from(given: dict[str, Any]) -> dict[str, Any]:
    """The run an earlier answer was given at, when it is known."""
    return {"from_run_id": given["from_run_id"]} if given.get("from_run_id") else {}


def _cards(items: list[dict[str, Any]]) -> list[list[tuple[str, list[dict[str, Any]]]]]:
    """The cards to ask: one line per word read as missing whatever its columns, one per other
    suggestion, at most ``MAX_LINES`` lines a card."""
    lines: dict[str, tuple[str, list[dict[str, Any]]]] = {}
    for item in items:
        name = f"word:{item['answer']['word']}" if item["kind"] == "na_word" else _key(item)
        lines.setdefault(name, (item["line"], []))[1].append(item)
    out = []
    for line, members in lines.values():
        if len(members) > 1:
            word = members[0]["answer"]["word"]
            columns = short_list([m["column"] for m in members])
            line = f"the word {word!r} means no answer in {len(members)} columns ({columns})"
        out.append((line, members))
    return [out[i : i + MAX_LINES] for i in range(0, len(out), MAX_LINES)]


def settle(ctx: Any, ws: Workspace) -> None:
    """Reuse the answers an earlier run gave on the same file for the same suggestion; then, when
    at least ``GROUP_MIN`` suggestions not asked before still wait, ask them on cards of at most
    ``MAX_LINES`` lines. Keeping them all applies every answer of the card; one by one leaves each
    to the tool that asks it alone. The cards are put to the researcher first, and only writing
    the answers waits for the screening, so a person reads while it computes."""
    if items := pending(ws):
        apply_early(ws, ask_early(ctx, ws, items))
    ask_orders(ctx, ws)


def _mark_asked(ws: Workspace, items: list[dict[str, Any]]) -> None:
    held = recorded(ws)
    put(ws, OBJECT, {**held, "asked": [*held["asked"], *(_key(i) for i in items)]}, Actor.code)


def _put_card(ctx: Any, card: list[tuple[str, list[dict[str, Any]]]]) -> Any:
    """Put one card to the researcher and return the answer. It writes nothing: a run that stops
    while the card is open or after its answer asks the same card again and gets the stored answer,
    never a second question."""
    return ctx.ask(
        "Keep these readings of your data? Each one only confirms what the stage suggests:\n"
        + "\n".join(f"- {line}" for line, _ in card),
        [
            AskOption(
                id=KEEP_ALL,
                label="Keep all (recommended)",
                description="Every reading above is confirmed at once and recorded with the file.",
            ),
            AskOption(
                id=ONE_BY_ONE,
                label="One by one",
                description="Each reading is asked on its own, so you can change any of them.",
            ),
        ],
        KEEP_ALL,
        "each reading is a suggestion of the stage and none is confirmed until you say so",
        header=HEADER,
        action=READINGS_ACTION,
        counted=False,  # code asks the cards, not the agent, so they spend none of its questions
    )


def _finish_card(ws: Workspace, left: list[dict[str, Any]], answer: Any, now: str) -> None:
    if answer.option_id == KEEP_ALL and answer.by == "researcher":
        with under_answer(answer.ref("confirmations")):
            for item in left:
                _apply(ws, item, answer)
            _record(ws, left, now, earlier=False, answer=answer)
    elif answer.option_id == KEEP_ALL and answer.by == "agent":
        # an auto run published "Keep all" as an assumption: the stage follows it, and says it is
        # the run's assumption, not an answer of the researcher
        for item in left:
            _assume(ws, item)
        _note_assumed(ws, left, now)


def _assume(ws: Workspace, item: dict[str, Any]) -> None:
    """What an assumed "keep" does for one suggestion: the reading stands in the stage's own state
    and stays marked as not confirmed. Nothing is written in the researcher's name, and no value of
    the table changes."""
    if item["kind"] == "na_word":
        held = next(
            (
                a
                for a, cols in words.open_words(ws)
                if a["levels"] == [item["answer"]["word"]] and item["column"] in cols
            ),
            None,
        )
        if held is not None:
            words.close_columns(ws, held, [item["column"]], confirmed=False)
    elif item["kind"] == "key_meaning":
        rows = [
            {**row, "key_assumed": True} if row["column"] == item["column"] else row
            for row in dictionary_of(ws)
        ]
        put(ws, "dictionary", rows, Actor.code)
    else:
        orders.assume(ws, item["column"])


def _note_assumed(ws: Workspace, items: list[dict[str, Any]], at: str) -> None:
    """Keep the readings an auto run assumed apart from the answers of the researcher: a later run
    on the same file never reuses them as an answer."""
    held = recorded(ws)
    new = [
        {"kind": i["kind"], "column": i["column"], "answer": i["answer"], "at": at} for i in items
    ]
    put(ws, OBJECT, {**held, "assumed": [*held.get("assumed", []), *new]}, Actor.code)


@dataclass
class Early:
    """The cards put to the researcher before the stage's reading is done, and the answers an
    earlier run gave to other suggestions. Nothing of it is in the workspace until ``apply_early``:
    asking only waits for a person, and applying writes."""

    now: str
    reused: list[dict[str, Any]] = field(default_factory=list)
    cards: list[tuple[list[tuple[str, list[dict[str, Any]]]], Any]] = field(default_factory=list)


def ask_early(ctx: Any, ws: Workspace, items: list[dict[str, Any]]) -> Early:
    """Put the cards for ``items`` (suggestions from the first answers of the table: no card waits
    for the rest of the reading), as ``settle`` does for every suggestion that waits. It reads the
    workspace but never writes it, and it waits for no derived object, so it can stand open while
    the reading goes on."""
    early = Early(datetime.now(UTC).date().isoformat())
    prior = _prior(ctx, ws)
    early.reused = [r for i in items if (r := _reusable(i, prior.get(_key(i)))) is not None]
    skipped = {_key(i) for i in early.reused} | set(recorded(ws)["asked"])
    left = [i for i in items if _key(i) not in skipped]
    if len(left) >= GROUP_MIN:
        early.cards = [(card, _put_card(ctx, card)) for card in _cards(left)]
    return early


def apply_early(ws: Workspace, early: Early) -> None:
    """Write what ``ask_early`` gathered: the reused answers, then each card as it was answered."""
    if not early.reused and not early.cards:
        return
    kept = any(a.option_id == KEEP_ALL and a.by in ("researcher", "agent") for _, a in early.cards)
    if early.reused or kept:
        # an answer applied here changes what a screening reads; a card left to its own question
        # writes only that it was asked, which no screening reads
        wait_for_derived((screen.DERIVED,))
    if early.reused:
        # recorded first: the record of an applied answer cites the run it was given at
        _record(ws, early.reused, early.now, earlier=True)
        for item in early.reused:
            _apply(ws, item)
    for card, answer in early.cards:
        left = [m for _, members in card for m in members]
        _mark_asked(ws, left)
        _finish_card(ws, left, answer, early.now)


def snapshot(ws: Workspace) -> list[Confirmation]:
    return [Confirmation.model_validate(a) for a in recorded(ws)["answers"]]


#: What an answer about a suspect code, a time or the 0s of the outcome says, as the card prints it.
_CODE_SAID = {CODE_MISSING: "read as missing", CODE_KEEP: "kept as a real value"}
_TIME_SAID = {
    "before": "recorded before the exposure",
    "concurrent": "recorded at the same time as the exposure",
    "after": "recorded after the exposure",
    "unknown": "when it was recorded is not known",
}
_FLOOR_SAID = {
    outcome_floor.KEEP: "the 0s are real lowest values",
    outcome_floor.EXCLUDE: "the 0s are values nobody measured",
}


def _said(kind: str, answer: dict[str, Any]) -> str:
    """What the researcher answered, in the words the card prints; empty for an answer it cannot
    state."""
    if kind == CODE_KIND:
        values = answer.get("values") or {}
        return "; ".join(f"{v} {_CODE_SAID.get(s, s)}" for v, s in values.items())
    if kind == TIME_KIND:
        return _TIME_SAID.get(str(answer.get("tier")), "")
    if kind == outcome_floor.KIND:
        return _FLOOR_SAID.get(str(answer.get("status")), "")
    if kind == "na_word":
        return f'"{answer.get("word")}" means no answer' if answer.get("word") else ""
    if kind == "key_meaning":
        return str(answer.get("meaning") or "")
    if answer.get("status") == "not_ordered":
        return "the labels have no order"
    labels = [x["label"] if isinstance(x, dict) else str(x) for x in answer.get("labels") or []]
    return " < ".join(labels)


def lines(ws: Workspace) -> list[str]:
    """One line per answer for the data card, with what it says, naming an answer an earlier run
    gave."""
    out = []
    for a in snapshot(ws):
        run = f" (run {a.from_run_id})" if a.from_run_id else ""
        where = f"confirmed at an earlier run on the same file{run}, {a.at}" if a.earlier else a.at
        said = _said(a.kind, a.answer if isinstance(a.answer, dict) else {})
        out.append(
            f"- {a.kind.replace('_', ' ')} of {a.column}: {f'{said} ({where})' if said else where}"
        )
    out += [
        f"- {a['kind'].replace('_', ' ')} of {a['column']}: kept as an assumption of an auto run, "
        f"{a['at']}; the researcher has not confirmed it"
        for a in recorded(ws).get("assumed", [])
    ]
    return out


# -- the order of a column's labels ----------------------------------------------------------


def proposed_orders(ws: Workspace) -> dict[str, list[str]]:
    """The labels of each column lowest first, as a model proposed them: the order it sent when it
    described the column, replaced by the coding of its ordered labels when there is one. A
    proposal of fewer than two labels is none."""
    found = {c: list(labels) for c, labels in (ws.get(ORDER_PROPOSALS) or {}).items()}
    for column, entry in orders.encodings(ws).items():
        found[column] = [x["label"] for x in entry["labels"]]
    # Fewer than two labels order nothing: there is no order to put to the researcher.
    return {c: labels for c, labels in found.items() if len(labels) >= 2}


def _order_answers(ws: Workspace) -> dict[str, dict[str, Any]]:
    """The answers about an order, by column; a later answer replaces an earlier one."""
    return {a["column"]: a["answer"] for a in recorded(ws)["answers"] if a["kind"] == ORDER_KIND}


def confirmed_orders(ws: Workspace) -> dict[str, list[str]]:
    """The labels of each column lowest first in an order the researcher confirmed: a coding they
    confirmed, or the answer to the question about the order. The answer they gave last wins, and
    a column they said is not ordered has none."""
    coded = {
        column: [x["label"] for x in entry["labels"]]
        for column, entry in orders.encodings(ws).items()
        if orders.in_force(entry)
    }
    found = dict(coded)  # a coding confirmed with no record of the answer still counts
    for a in recorded(ws).get("assumed", []):  # an auto run kept this order as an assumption
        if a["kind"] == ORDER_KIND:
            found[a["column"]] = list(a["answer"]["labels"])
    for a in recorded(ws)["answers"]:  # in the order they were given
        column, answer = a["column"], a["answer"]
        if a["kind"] == "order_coding" and column in coded:
            found[column] = coded[column]
        elif a["kind"] == ORDER_KIND and answer["status"] == "confirmed":
            found[column] = list(answer["labels"])
        elif a["kind"] == ORDER_KIND:
            found.pop(column, None)
    return found


def _ceilings(facts: Any, limits: Any) -> dict[tuple[str, str], str]:
    return {(p.exposure, p.outcome): p.claim_ceiling for p in pair_fitness(facts, limits)}


def _moving(
    ws: Workspace, columns: list[str], proposals: dict[str, list[str]]
) -> list[dict[str, Any]]:
    """The ``columns`` whose proposed order changes the ceiling of a pair, as ``orders_due`` says,
    on the facts of the workspace as they stand; none before a split is drawn."""
    facts, limits = derived.pair_facts(ws), limits_of(ws)
    if facts.confirmation_share is None:
        return []
    now, found = _ceilings(facts, limits), []
    for column in columns:
        ordered = {**facts.ordered, column: proposals[column]}
        read = _ceilings(replace(facts, ordered=ordered), limits)
        if any(read[pair] != now[pair] for pair in read):
            named = [f"{e} and {o}" for e, o in pairs_of(facts.question_map) if column in (e, o)]
            found.append({"column": column, "labels": proposals[column], "pairs": named})
    return found


def orders_due(ws: Workspace) -> list[dict[str, Any]]:
    """The columns of the question whose proposed order nobody settled and would change the claim
    ceiling of a pair: ``column``, ``labels`` and the ``pairs`` of the question that name it
    (``exposure and outcome``). Code counts each pair both ways, and only after the screening is
    done: a copy of one column by another holds the ceiling down either way, so the screening can
    only take a column off the list, never put one on it. The wait therefore comes only when a
    column is due before it, and the question is judged again after it: a replay then puts the
    same question."""
    proposals = proposed_orders(ws)
    settled = set(_order_answers(ws)) | set(confirmed_orders(ws))
    settled |= {k.partition(":")[2] for k in recorded(ws)["asked"] if k.startswith(ORDER_KIND)}
    open_columns = [c for c in explored_columns(ws) if c in proposals and c not in settled]
    if not open_columns or not _moving(ws, open_columns, proposals):
        return []
    wait_for_derived((screen.DERIVED,))
    if screen.skipped_for_pairs(ws) is None:  # the screening has not run
        return []
    return _moving(ws, open_columns, proposals)


def _order_question(item: dict[str, Any]) -> str:
    return (
        f"Do the labels of {item['column']} have an order? Read as ordered levels, a pair may "
        f"carry a stronger claim than as unordered labels ({'; '.join(item['pairs'])}). A model "
        f"proposes, lowest first: {' < '.join(item['labels'])}. To give another order, type the "
        "labels lowest first, separated by semicolons."
    )


def _order_options() -> list[AskOption]:
    return [
        AskOption(
            id=ORDER_YES,
            label="Yes, in this order (recommended)",
            description="The labels are read as ordered levels in the order shown.",
        ),
        AskOption(
            id=ORDER_NO,
            label="No, they are not ordered",
            description="The labels stay unordered categories and the ceiling stays as it is.",
        ),
    ]


def _typed_order(text: str, labels: list[str]) -> list[str] | None:
    """The order the researcher typed (labels lowest first, split at ``;``, ``<`` or a new line),
    or None when it does not name each label of the column exactly once."""
    typed = [x.strip() for x in re.split(r"[;<\n]", text) if x.strip()]
    return typed if len(typed) == len(set(typed)) and set(typed) == set(labels) else None


def _order_answer(answer: Any, labels: list[str]) -> dict[str, Any] | None:
    """What the researcher's answer says about the order, or None when it says nothing usable."""
    if answer is None or answer.by != "researcher":
        return None
    if answer.option_id == ORDER_YES:
        return {"status": "confirmed", "labels": labels}
    if answer.option_id == ORDER_NO:
        return {"status": "not_ordered"}
    typed = _typed_order(answer.text or "", labels)
    return None if typed is None else {"status": "confirmed", "labels": typed}


def _earlier_order(given: dict[str, Any] | None, labels: list[str]) -> dict[str, Any] | None:
    """The answer an earlier run gave on this file, when it still fits the labels of the column."""
    if given is None:
        return None
    answer = given["answer"]
    if answer.get("status") == "not_ordered":
        return {"status": "not_ordered"}
    kept = list(answer.get("labels") or [])
    fits = answer.get("status") == "confirmed" and len(kept) == len(set(kept))
    return {"status": "confirmed", "labels": kept} if fits and set(kept) == set(labels) else None


def ask_orders(ctx: Any, ws: Workspace) -> None:
    """Settle each order that would change a ceiling: reuse the answer an earlier run gave on the
    same file, else ask the researcher once. A researcher who is away, an answer an agent gave in
    an auto run and a typed order that names the labels wrongly confirm nothing: the labels stay
    unordered and the run records an assumption. Every column is asked once."""
    for item in orders_due(ws):
        column, labels = item["column"], item["labels"]
        question, options = _order_question(item), _order_options()
        prior = _prior(ctx, ws).get(f"{ORDER_KIND}:{column}")
        kept = _earlier_order(prior, labels)
        reused = kept is not None
        at = prior["at"] if reused else datetime.now(UTC).date().isoformat()
        if not reused:
            away = policy_for(ctx.request).presence is Presence.away
            answer = None if away else _put_order(ctx, question, options)
            kept = _order_answer(answer, labels)
            if kept is None and (answer is None or answer.by == "researcher"):
                # an agent's answer in an auto run was assumed by the engine itself
                why = "the researcher is away" if answer is None else "the answer named no order"
                ctx.assume(question, [o.label for o in options], options[1].label, why)
            elif kept is None and answer.option_id == ORDER_YES:
                # an auto run published "Yes, in this order" as its assumption: the order stands
                # as the run's, marked as not confirmed
                _note_assumed(
                    ws,
                    [{"kind": ORDER_KIND, "column": column, "answer": {"labels": labels}}],
                    at,
                )
        held = recorded(ws)
        asked = [*held["asked"], f"{ORDER_KIND}:{column}"]
        put(ws, OBJECT, {**held, "asked": asked}, Actor.code)
        if kept is not None:
            entry = [{"kind": ORDER_KIND, "column": column, "answer": kept, **_from(prior or {})}]
            if reused:
                _record(ws, entry, at, reused)
            else:
                with under_answer(answer.ref("order")):
                    _record(ws, entry, at, reused, answer)


def _put_order(ctx: Any, question: str, options: list[AskOption]) -> Any:
    return ctx.ask(
        question,
        options,
        ORDER_YES,
        "only you can say whether these labels have an order; without an answer they stay "
        "unordered categories and the claim ceiling stays where it is",
        header=ORDER_HEADER,
        action=ORDER_ACTION,
        counted=False,  # code asks it, not the agent, so it spends none of the agent's questions
    )


# -- the 0s of an outcome ----------------------------------------------------------------------


#: The question of the zeros when the agent did not write one: a fixed question under a static
#: label, then the facts as fields. It states nothing the facts do not.
_FLOOR_ASK = "Are these 0s real lowest scores, or values nobody measured?"
_FLOOR_ASK_VI = "Các số 0 này là điểm thấp nhất thật, hay là giá trị chưa ai đo?"
_FLOOR_OPTIONS_VI = {
    "Keep: they are real scores": "Giữ: đó là điểm thật",
    "The 0s count as the lowest score and nothing more is asked.": (
        "Các số 0 được tính là điểm thấp nhất và không hỏi thêm."
    ),
    "Exclude: they are missing values": "Loại: đó là giá trị thiếu",
    (
        "The 0s are read as no measure; the main analysis leaves them out and a later "
        "stage reads them back in."
    ): (
        "Các số 0 được đọc là chưa đo; phân tích chính bỏ chúng ra và một giai đoạn sau đọc "
        "chúng trở lại."
    ),
    "Not known: keep them and analyse both ways": (
        "Chưa biết: giữ chúng và phân tích theo cả hai cách"
    ),
    (
        "Nothing is confirmed; the 0s stay as recorded, the doubt stays open and the analysis is "
        "also run without them."
    ): (
        "Không xác nhận gì; các số 0 giữ như đã ghi, nghi vấn vẫn mở và phân tích cũng được chạy "
        "thêm không có chúng."
    ),
}
_FLOOR_WHY = (
    "only you know whether a person with a 0 sat the last measure; without an answer the 0s "
    "stay as real scores, the limit stays and the analysis is also run without them"
)
_FLOOR_WHY_VI = (
    "chỉ bạn biết người có số 0 có dự lần đo cuối hay không; nếu không có câu trả lời, các số 0 "
    "vẫn là điểm thật, giới hạn được giữ và phân tích cũng được chạy thêm không có chúng"
)


def _floor_facts(item: dict[str, Any]) -> str:
    """The facts of the zeros as fields: the column, the rows that are 0 and the columns of its own
    measurement that are above 0 on them."""
    return f"{item['column']} = 0 | {outcome_floor.counted(item)} | {', '.join(item['earlier'])}"


def _floor_question(item: dict[str, Any]) -> str:
    return f"{_FLOOR_ASK}\n\n{_floor_facts(item)}"


add_words(
    "vi",
    phrases={**_FLOOR_OPTIONS_VI, _FLOOR_WHY: _FLOOR_WHY_VI, _FLOOR_ASK: _FLOOR_ASK_VI},
    headers={FLOOR_HEADER: "Số 0"},
)


def _floor_options() -> list[AskOption]:
    return [
        AskOption(
            id=outcome_floor.KEEP,
            label="Keep: they are real scores",
            description="The 0s count as the lowest score and nothing more is asked.",
        ),
        AskOption(
            id=outcome_floor.EXCLUDE,
            label="Exclude: they are missing values",
            description=(
                "The 0s are read as no measure; the main analysis leaves them out and a later "
                "stage reads them back in."
            ),
        ),
        AskOption(
            id=CODE_UNKNOWN,
            label="Not known: keep them and analyse both ways",
            description=(
                "Nothing is confirmed; the 0s stay as recorded, the doubt stays open and the "
                "analysis is also run without them."
            ),
        ),
    ]


def _floor_answer(answer: Any, earlier: list[str]) -> dict[str, Any] | None:
    """What the researcher's answer says about the 0s, or None when it says nothing usable."""
    if answer is None or answer.by != "researcher":
        return None
    if answer.option_id in (outcome_floor.KEEP, outcome_floor.EXCLUDE):
        return {"status": answer.option_id, "earlier": earlier}
    return None


def ask_floor(ctx: Any, ws: Workspace, said: str = "") -> None:
    """Ask once, for each outcome with 0s that may be missing values, whether to keep them or read
    them as missing: reuse the answer an earlier run gave on the same file, else ask. A researcher
    who is away, an answer an agent gave in an auto run and a reply that picks neither confirm
    nothing: the rows stay as real 0s, the limit stays and the analysis is also run without them.
    The values never change: the answer is the researcher's reading, kept with the file."""
    wait_for_derived((screen.DERIVED,))
    asked = set(recorded(ws)["asked"])
    for item in outcome_floor.due(ws):
        column, earlier = item["column"], item["earlier"]
        key = f"{outcome_floor.KIND}:{column}"
        if key in asked:
            continue
        # the agent's own words when it asked; code's template only for a question nobody asked
        facts = _floor_facts(item)
        question = agent_question(said, facts) if said else _floor_question(item)
        options = _floor_options()
        prior = _prior(ctx, ws).get(key)
        kept = None if prior is None else _floor_answer_of(prior["answer"], earlier)
        reused = kept is not None
        at = prior["at"] if reused else datetime.now(UTC).date().isoformat()
        if not reused:
            away = policy_for(ctx.request).presence is Presence.away
            answer = (
                None if away else _put_floor(ctx, question, options, agent_words(ws, said, facts))
            )
            kept = _floor_answer(answer, earlier)
            if kept is None and (answer is None or answer.by == "researcher"):
                why = (
                    "the researcher is away"
                    if answer is None
                    else "the researcher does not know"
                    if answer.option_id == CODE_UNKNOWN
                    else "the answer chose neither"
                )
                if answer is not None and answer.option_id == CODE_UNKNOWN:
                    _note_not_known(ws, [key])
                # what the run does with no answer: the 0s stay and are analysed both ways
                unknown = next(o.label for o in options if o.id == CODE_UNKNOWN)
                ctx.assume(question, [o.label for o in options], unknown, why)
        held = recorded(ws)
        put(ws, OBJECT, {**held, "asked": [*held["asked"], key]}, Actor.code)
        if kept is not None:
            entry = [
                {"kind": outcome_floor.KIND, "column": column, "answer": kept, **_from(prior or {})}
            ]
            if reused:
                _record(ws, entry, at, reused)
            else:
                with under_answer(answer.ref("floor")):
                    _record(ws, entry, at, reused, answer)


def _floor_answer_of(given: dict[str, Any], earlier: list[str]) -> dict[str, Any] | None:
    """The answer an earlier run gave on this file, when it names one of the two readings."""
    status = given.get("status")
    if status in (outcome_floor.KEEP, outcome_floor.EXCLUDE):
        return {"status": status, "earlier": earlier}
    return None


def _put_floor(ctx: Any, question: str, options: list[AskOption], words: dict[str, Any]) -> Any:
    return ctx.ask(
        question,
        options,
        # no reading is picked for the researcher: only they know whether a 0 was measured
        CODE_UNKNOWN,
        _FLOOR_WHY,
        header=FLOOR_HEADER,
        action=FLOOR_ACTION,
        counted=False,  # code asks it, not the agent, so it spends none of the agent's questions
        **words,
    )


# -- the codes that may stand for a missing value -----------------------------------------------


CODES_HEADER = "Missing code"
#: The question of the codes when the agent did not write one: a fixed question, then the facts.
_CODES_ASK = "Do these values stand for a missing answer, or are they real values?"
_CODES_ASK_VI = "Các giá trị này là câu trả lời bị thiếu, hay là giá trị thật?"
_CODES_MISSING = "Missing: read them as missing values"
_CODES_MISSING_WHY = (
    "Every value listed is read as no measure; the values stay in the table and the analyses "
    "leave those rows out."
)
_CODES_UNKNOWN = "Not known: keep the values and analyse both ways"
_CODES_UNKNOWN_WHY = (
    "Nothing is confirmed; the values stay as recorded, the doubt stays open and the analyses "
    "are computed both ways, with the rows and without them."
)
_CODES_KEEP = "Keep: they are real values"
_CODES_KEEP_WHY = "Every value listed counts as a real value and nothing more is asked about it."
_CODES_EACH = "One by one"
_CODES_EACH_WHY = "Each value is asked on its own, so you can read some as missing."
_CODES_WHY = (
    "only you know whether a recorded value such as 0 stands for a measure nobody took; without "
    "an answer the values stay in the table, with their limit, and the analysis is also run "
    "without them"
)
add_words(
    "vi",
    phrases={
        _CODES_ASK: _CODES_ASK_VI,
        _CODES_MISSING: "Thiếu: đọc chúng là giá trị thiếu",
        _CODES_MISSING_WHY: (
            "Mọi giá trị được nêu được đọc là chưa đo; giá trị vẫn nằm trong bảng và các phân "
            "tích bỏ những dòng đó ra."
        ),
        _CODES_UNKNOWN: "Chưa biết: giữ nguyên giá trị và phân tích theo cả hai cách",
        _CODES_UNKNOWN_WHY: (
            "Không xác nhận gì; giá trị giữ như đã ghi, nghi vấn vẫn mở và các phân tích được "
            "tính theo cả hai cách, có và không có những dòng đó."
        ),
        _CODES_KEEP: "Giữ: đó là giá trị thật",
        _CODES_KEEP_WHY: "Mọi giá trị được nêu được tính là giá trị thật và không hỏi thêm.",
        _CODES_EACH: "Từng giá trị một",
        _CODES_EACH_WHY: "Mỗi giá trị được hỏi riêng, để bạn đọc một số là thiếu.",
        _CODES_WHY: (
            "chỉ bạn biết một giá trị đã ghi như 0 có nghĩa là phép đo chưa ai thực hiện hay "
            "không; nếu không có câu trả lời, các giá trị vẫn nằm trong bảng kèm giới hạn của "
            "chúng và phân tích cũng được chạy thêm không có chúng"
        ),
    },
    headers={CODES_HEADER: "Mã thiếu"},
)


def codes_due(ws: Workspace) -> list[dict[str, Any]]:
    """The suspect codes on a column of the question that nobody ruled on: a value far from the
    rest of the column, held by enough rows to name, that no recipe step answers and no rule the
    researcher confirmed rules out. Each has its ``anomaly_id``, ``column``, ``value`` and the
    ``n_rows`` that hold it."""
    asked = set(scope_columns(ws))
    cut = {step.cites for step in derived.recipe_steps(ws)}
    return [
        {
            "anomaly_id": a["id"],
            "column": a["columns"][0],
            "value": str(a["value"]),
            "n_rows": a["counts"]["n_rows"],
        }
        for a in anomalies_of(ws)
        if a["kind"] == CODE_KIND
        and a["columns"][0] in asked
        and a["id"] not in cut
        and not derived.rule_backs(ws, a["columns"][0], str(a["value"]))
    ]


def _code_key(item: dict[str, Any]) -> str:
    return f"{CODE_KIND}:{item['column']}:{item['value']}"


def codes_open(ws: Workspace) -> list[dict[str, Any]]:
    """The suspect codes of the question the researcher has not been asked about yet."""
    asked = set(recorded(ws)["asked"])
    said = code_answers(ws)
    return [i for i in codes_due(ws) if i["anomaly_id"] not in said and _code_key(i) not in asked]


def _code_facts(items: list[dict[str, Any]]) -> str:
    """The facts of the codes as fields, one line each: the column, the value and its rows."""
    return "\n".join(
        f"{i['column']} = {i['value']} | "
        + (f"{i['n_rows']} rows" if i["n_rows"] is not None else "few rows (count withheld)")
        for i in items
    )


def _codes_options(each: bool = False) -> list[AskOption]:
    """The options of a codes card (a gate holds at most three): one value is read as missing,
    kept or not known; several are read all as missing, all kept, or one by one, where each card
    offers not known."""
    options = [
        AskOption(id=CODE_MISSING, label=_CODES_MISSING, description=_CODES_MISSING_WHY),
        AskOption(id=CODE_KEEP, label=_CODES_KEEP, description=_CODES_KEEP_WHY),
    ]
    last = (
        AskOption(id=ONE_BY_ONE, label=_CODES_EACH, description=_CODES_EACH_WHY)
        if each
        else AskOption(id=CODE_UNKNOWN, label=_CODES_UNKNOWN, description=_CODES_UNKNOWN_WHY)
    )
    return [*options, last]


def _put_codes(
    ctx: Any, question: str, words: dict[str, Any], each: bool = False, recommend: str = ""
) -> Any:
    return ctx.ask(
        question,
        _codes_options(each),
        # the agent's reading; when it gave none, no reading is picked for the researcher
        recommend
        if recommend in (CODE_MISSING, CODE_KEEP)
        else (ONE_BY_ONE if each else CODE_UNKNOWN),
        _CODES_WHY,
        header=CODES_HEADER,
        action=CODES_ACTION,
        counted=False,  # code asks it, not the agent, so it spends none of the agent's questions
        **words,
    )


def _record_codes(
    ws: Workspace,
    said: dict[tuple[str, str], str],
    at: str,
    earlier: bool,
    from_run: dict[str, dict[str, Any]],
    answer: Any | None = None,
) -> None:
    """Record what was said about each code, one confirmation per column."""
    columns: dict[str, dict[str, str]] = {}
    for (column, value), status in said.items():
        columns.setdefault(column, {})[value] = status
    entries = [
        {"kind": CODE_KIND, "column": c, "answer": {"values": v}, **from_run.get(c, {})}
        for c, v in columns.items()
    ]
    _record(ws, entries, at, earlier, answer)


def _answered_codes(answer: Any) -> bool:
    return (
        answer is not None
        and answer.by == "researcher"
        and answer.option_id in (CODE_MISSING, CODE_KEEP)
    )


def _note_not_known(ws: Workspace, keys: list[str]) -> None:
    """Keep the questions the researcher answered "not known", apart from the ones nobody answered:
    both leave the values as they are, but a limit must say which of the two it is."""
    held = recorded(ws)
    kept = held.get("not_known", [])
    put(ws, OBJECT, {**held, "not_known": [*kept, *(k for k in keys if k not in kept)]}, Actor.code)


def _finish_codes(ws: Workspace, items: list[dict[str, Any]], answer: Any, now: str) -> None:
    if answer is not None and answer.by == "researcher" and answer.option_id == CODE_UNKNOWN:
        _note_not_known(ws, [_code_key(i) for i in items])
    if _answered_codes(answer):
        said = {(i["column"], i["value"]): answer.option_id for i in items}
        with under_answer(answer.ref("codes")):
            _record_codes(ws, said, now, False, {}, answer)


def _ask_codes(
    ctx: Any, ws: Workspace, items: list[dict[str, Any]], said: str, now: str, recommend: str = ""
) -> bool:
    facts = _code_facts(items)
    question = agent_question(said, facts) if said else f"{_CODES_ASK}\n\n{facts}"
    answer = _put_codes(
        ctx, question, agent_words(ws, said, facts), each=len(items) > 1, recommend=recommend
    )
    if answer is not None and answer.by == "researcher" and answer.option_id == ONE_BY_ONE:
        for item in items:
            one = f"{_CODES_ASK}\n\n{_code_facts([item])}"
            _finish_codes(
                ws, [item], _put_codes(ctx, one, {}, each=False, recommend=recommend), now
            )
        return True
    _finish_codes(ws, items, answer, now)
    if not _answered_codes(answer):
        if answer is None:
            why = "no answer"
        elif answer.by == "researcher":
            why = "the researcher does not know"
        else:
            why = "the answer was not the researcher's"
        # what the run does with no answer: the values stay and are analysed both ways
        options = _codes_options()
        unknown = next(o.label for o in options if o.id == CODE_UNKNOWN)
        ctx.assume(question, [o.label for o in options], unknown, why)
    return answer is not None and (answer.by == "researcher" or bool(answer.gate_id))


def named_code_items(
    ws: Workspace, counted: dict[tuple[str, str], int | None]
) -> list[dict[str, Any]]:
    """The values the agent named that no screening flagged, as items of the same card: each
    ``(column, value)`` with the rows that hold it (``counted``; None when the count is below the
    floor of a cell and withheld), not asked or answered before."""
    asked = set(recorded(ws)["asked"])
    said = {
        (a.column, str(v))
        for a in snapshot(ws)
        if a.kind == CODE_KIND
        for v in a.answer.get("values", {})
    }
    return [
        {"anomaly_id": f"named:{column}:{value}", "column": column, "value": value, "n_rows": n}
        for (column, value), n in counted.items()
        if (column, value) not in said and f"{CODE_KIND}:{column}:{value}" not in asked
    ]


def ask_codes(
    ctx: Any,
    ws: Workspace,
    said: str = "",
    recommend: str = "",
    named: list[dict[str, Any]] | None = None,
) -> bool:
    """Ask once, for the suspect codes of the question, whether they stand for a missing answer:
    reuse what an earlier run said on the same file about the same value, else put one card for all
    of them, or one card each when the researcher asks for it. A researcher who is away, an answer
    an agent gave in an auto run and a reply that picks neither reading confirm nothing: the values
    stay with their limit and a later stage analyses the column both ways. The values never change
    here: the answer is the researcher's reading, kept with the file."""
    named = named or []
    if named:
        earlier_named = ws.get(NAMED_SUSPECT_CODES) or []
        keys = list(dict.fromkeys([*earlier_named, *(_code_key(n) for n in named)]))
        put(ws, NAMED_SUSPECT_CODES, keys, Actor.agent)
    items = codes_open(ws)
    items += [
        n
        for n in named
        if (n["column"], n["value"]) not in {(i["column"], i["value"]) for i in items}
    ]
    if not items:
        return False
    earlier: dict[tuple[str, str], dict[str, Any]] = {}
    for given in _prior(ctx, ws).values():
        if given["kind"] == CODE_KIND:
            for value, status in (given["answer"].get("values") or {}).items():
                if status in (CODE_MISSING, CODE_KEEP):
                    earlier[(given["column"], str(value))] = {**given, "status": status}
    for (column, value), given in earlier.items():
        if any((i["column"], i["value"]) == (column, value) for i in items):
            _record_codes(
                ws, {(column, value): given["status"]}, given["at"], True, {column: _from(given)}
            )
    left = [i for i in items if (i["column"], i["value"]) not in earlier]
    if (
        left
        and policy_for(ctx.request).presence is not Presence.away
        and _ask_codes(ctx, ws, left, said, datetime.now(UTC).date().isoformat(), recommend)
    ):
        held = recorded(ws)
        put(
            ws,
            OBJECT,
            {**held, "asked": [*held["asked"], *(_code_key(i) for i in left)]},
            Actor.code,
        )
        return True
    return False


# -- when each column was recorded ------------------------------------------------------------


def _answered_against(timeline: Timeline, column: str, exposure: str | None) -> bool:
    """Whether the researcher already answered the time of ``column`` as a comparison: against the
    exposure, or, in an open case with no exposure, against any column ("cannot tell" included)."""
    if exposure is not None:
        claim = timeline.relative_time(column, exposure)
        return claim is not None and claim.source == "researcher"
    return any(
        claim.source == "researcher" and column in (name, inquiry.reference)
        for inquiry in timeline.measurement_timing
        for name, claim in inquiry.columns.items()
    )


def time_items(ws: Workspace) -> list[dict[str, Any]]:
    """The tier the stage proposes for each column the researcher has not answered, from the
    timeline (``derived.timeline_of``): ``column``, the ``tier`` (``unknown`` when none is
    proposed), the ``quote`` and ``locator`` of the passage it rests on, whether an independent
    reading of that passage ``agrees``, and the ``end`` of the question it is. The outcome comes
    first; a key has no time, and the exposure has none either: every time is relative to it."""
    timeline = derived.timeline_of(ws)
    if timeline is None:
        return []
    exposure, outcome = time_reading.anchors(ws)
    ends = {outcome: "the outcome"} if outcome else {}
    keys = {r["column"] for r in dictionary_of(ws) if r.get("role") == "key"}
    records = ledger.held(ws)
    found = []
    for column in dict.fromkeys([*ends, *timeline.columns]):
        claim = timeline.columns.get(column)
        if claim is None or column in keys or column == exposure or claim.source == "researcher":
            continue
        if _answered_against(timeline, column, exposure):
            continue
        record = ledger.in_force(records, COLUMN_TIME, column)
        reading = record.time_reading if record is not None else None
        evidence = claim.evidence
        # a second reading that disagreed leaves the proposal unknown: "accept all" must not
        # confirm a tier the independent reading did not allow
        allowed = claim.value in TIME_TIERS and (reading is None or reading.agrees)
        found.append(
            {
                "column": column,
                "tier": str(claim.value) if allowed else "unknown",
                "quote": evidence.quote if evidence is not None else "",
                "locator": evidence.locator if evidence is not None else "",
                "agrees": reading is not None and reading.agrees,
                "end": ends.get(column, ""),
            }
        )
    return found


def _time_line(item: dict[str, Any]) -> str:
    end = f" ({item['end']})" if item["end"] else ""
    if not item["quote"]:
        return f"- {item['column']}{end}: no passage dates it"
    quote = item["quote"]
    quote = quote if len(quote) <= _QUOTE_CHARS else quote[: _QUOTE_CHARS - 3] + "..."
    second = "; a second reading agrees" if item["agrees"] else ""
    return f'- {item["column"]}{end}: "{quote}" ({item["locator"]}){second}'


def _time_groups(items: list[dict[str, Any]]) -> list[str]:
    """The tiers in groups, each column with the passage it rests on: the facts of the card."""
    return [
        f"{label}:\n" + "\n".join(_time_line(i) for i in members)
        for tier, label in _TIME_GROUPS.items()
        if (members := [i for i in items if i["tier"] == tier])
    ]


def time_data(items: list[dict[str, Any]], exposure: str | None) -> dict[str, Any]:
    """The times a card asks about, as data beside its words: each column with the time the stage
    proposes and the passage it rests on. The words of a card are cut to the length of a gate, so
    the columns an approval confirms travel whole here."""
    return {
        "kind": TIME_KIND,
        "reference": exposure or "",
        "rows": [
            {
                "column": i["column"],
                "tier": i["tier"],
                "end": i["end"],
                "quote": i["quote"],
                "locator": i["locator"],
                "agrees": i["agrees"],
            }
            for i in items
        ],
    }


def _time_question(items: list[dict[str, Any]], exposure: str | None) -> str:
    """The card when the agent wrote no question: the tiers in groups with the passages they rest
    on, and how to type an answer. It states no fact beyond the groups."""
    reference = exposure or "the exposure"
    example = f"{items[0]['column']}: after"
    return (
        f"When was each column recorded, relative to {reference}?\n\n"
        + "\n\n".join(_time_groups(items))
        + f'\n\n"column: before, concurrent, after or unknown", one per line or after a ";" '
        f'(for example "{example}").'
    )


def _owed_outcome(items: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The outcome with no time the documents give: the one column the researcher decides."""
    return next((i for i in items if i["end"] and i["tier"] == "unknown"), None)


def _proposed_any(items: list[dict[str, Any]]) -> bool:
    """Whether some item holds a time the stage proposes, so that accepting all confirms one."""
    return any(i["tier"] != "unknown" for i in items)


_OWED_OPTIONS = {
    # the first answer is the default of an unanswered question: it asserts nothing
    "unknown": (
        "Not known: it stays unplaced",
        "Nothing is placed; the time of the outcome stays a limit.",
    ),
    "after": ("After the exposure", "Confirms the time of the outcome as yours."),
    "before": ("Before the exposure", "Confirms the time of the outcome as yours."),
}
_OWED_WHY = (
    "only you know when the outcome was recorded; it decides what the comparison means, and the "
    "design stage reads your answer instead of asking again"
)
_TIME_WHY = (
    "only you know how and when each column was recorded; the design stage reads your "
    "answer instead of asking each column again"
)
_RELATIVE_ASK = "When were these columns recorded relative to each reference?"
_RELATIVE_FORMAT = (
    "Use Other to enter one line per comparison: column: before, concurrent, after or unknown."
)
_RELATIVE_FORMAT_GROUPED = (
    "Use Other to enter one line per comparison: column @ reference: before, concurrent, "
    "after or unknown."
)
_TIME_ACCEPT_LABEL = "Accept all"
_TIME_ACCEPT_WHAT = "Every time shown is confirmed as yours at once."
_TIME_LEAVE_LABEL = "Leave them as proposals"
_TIME_LEAVE_WHAT = "Nothing is confirmed; the design stage asks only the columns its plan needs."

add_words(
    "vi",
    phrases={
        _RELATIVE_ASK: "Các cột dưới đây được ghi lúc nào so với từng cột mốc?",
        _RELATIVE_FORMAT: (
            "Chọn Khác và nhập mỗi so sánh trên một dòng theo mẫu cột: trước, cùng lúc, sau "
            "hoặc chưa rõ."
        ),
        _RELATIVE_FORMAT_GROUPED: (
            "Chọn Khác và nhập mỗi so sánh trên một dòng theo mẫu cột @ cột_mốc: trước, cùng "
            "lúc, sau hoặc chưa rõ."
        ),
        _OWED_OPTIONS["after"][0]: "Sau yếu tố nghiên cứu",
        _OWED_OPTIONS["before"][0]: "Trước yếu tố nghiên cứu",
        _OWED_OPTIONS["after"][1]: "Xác nhận thời điểm của kết quả là của bạn.",
        _OWED_OPTIONS["unknown"][0]: "Chưa rõ: để kết quả chưa xếp thứ tự",
        _OWED_OPTIONS["unknown"][1]: ("Không xếp gì; thời điểm của kết quả vẫn là một giới hạn."),
        _OWED_WHY: (
            "chỉ bạn biết kết quả được ghi lúc nào; điều đó quyết định phép so sánh có nghĩa gì, "
            "và giai đoạn thiết kế đọc câu trả lời của bạn thay vì hỏi lại"
        ),
        _TIME_WHY: (
            "chỉ bạn biết từng cột được ghi như thế nào và khi nào; giai đoạn thiết kế đọc câu "
            "trả lời của bạn thay vì hỏi lại từng cột"
        ),
        _TIME_ACCEPT_LABEL: "Chấp nhận tất cả",
        _TIME_ACCEPT_WHAT: "Mọi thời điểm được nêu đều được xác nhận là của bạn cùng một lúc.",
        _TIME_LEAVE_LABEL: "Giữ làm đề xuất",
        "Timing unknown": "Chưa rõ thời điểm",
        "Need the source documentation": "Cần tài liệu nguồn",
        _TIME_LEAVE_WHAT: (
            "Không xác nhận gì; giai đoạn thiết kế chỉ hỏi các cột mà kế hoạch của nó cần."
        ),
    },
    headers={TIME_HEADER: "Thời điểm"},
)


def _owed_options() -> list[AskOption]:
    """The outcome's order against the exposure: three answers, the most ``ctx.ask`` takes."""
    return [
        AskOption(id=f"{TIME_SAY}{word}", label=label, description=what)
        for word, (label, what) in _OWED_OPTIONS.items()
    ]


def _owed_question(owed: dict[str, Any], exposure: str) -> str:
    return (
        f"Was {owed['column']} recorded after {exposure}, before it, or is it unknown? Nothing "
        "is confirmed until you say so. Choose an answer, or type the time of any column."
    )


def _time_options() -> list[AskOption]:
    """Accept or leave the proposals of the card: only when some column holds a proposal."""
    return [
        AskOption(id=TIME_ACCEPT, label=_TIME_ACCEPT_LABEL, description=_TIME_ACCEPT_WHAT),
        AskOption(id=TIME_LEAVE, label=_TIME_LEAVE_LABEL, description=_TIME_LEAVE_WHAT),
    ]


def _without_column(word: str, columns: set[str]) -> str:
    """``word`` without a closing column name: the gate asks the order against the exposure, so
    ``before paid`` says ``before``."""
    parts = word.split()
    if len(parts) > 1 and typed_words.plain(parts[-1]) in {typed_words.plain(c) for c in columns}:
        return " ".join(parts[:-1])
    return word


#: A list mark or number before a typed line ("2) ", "- "), which is not part of the line.
_LINE_MARK = re.compile(r"^\s*(?:[-*\u2022]|\(?\d{1,2}[.)])\s*")


def _group_times(name: str, word: str, columns: set[str]) -> dict[str, str] | None:
    """A ``time: column, column`` line: the time for each column it lists, or None when the part
    before the colon is not a time word alone. Every listed name must be a column of the timeline,
    so a list that names something else is not read as a group."""
    said = typed_words.canonical(typed_words.TIMES, name)
    if said is None:
        return None
    listed = [c.strip().rstrip(".") for c in word.split(",") if c.strip().rstrip(".")]
    if not listed or any(c not in columns for c in listed):
        return None
    return dict.fromkeys(listed, said)


def _typed_times(text: str, columns: set[str]) -> tuple[dict[str, str], list[str]]:
    """The exceptions the researcher typed (``column: word``, or ``word: column, column`` for
    several columns of one time, split at ``;`` or a new line), read one line at a time against
    ``columns``: the times of the lines that are valid and, for every line, the decided line that
    says it was applied or why it was not read. A line that is not valid never voids the
    others."""
    found: dict[str, str] = {}
    echoes: list[str] = []
    for part in (_LINE_MARK.sub("", p).strip() for p in re.split(r"[;\n]", text)):
        if not part:
            continue
        name, sep, word = part.partition(":")
        if not sep:
            name, sep, word = part.partition("=")
        name = name.strip()
        group = _group_times(name, word, columns) if sep and name not in columns else None
        if group:
            found.update(group)
            said_word = next(iter(group.values()))
            echoes.append(
                f'{typed_words.ECHO_HEAD}{part}"{typed_words.ECHO_TIME_APPLIED}'
                f"{', '.join(group)} {said_word}."
            )
            continue
        said = (
            typed_words.canonical(typed_words.TIMES, _without_column(word, columns))
            if sep
            else None
        )
        head = f'{typed_words.ECHO_HEAD}{part}"'
        if not sep:
            reason = typed_words.NOT_A_TIME_LINE
        elif name not in columns:
            reason = typed_words.NOT_A_TIME_COLUMN
        elif said is None:
            reason = typed_words.NOT_A_TIME_WORD
        else:
            found[name] = said
            echoes.append(f"{head}{typed_words.ECHO_TIME_APPLIED}{name} {said}.")
            continue
        echoes.append(f"{head}{typed_words.ECHO_TIME_NOT_READ}{reason}.")
    return found, echoes


def _time_answer(
    answer: Any, items: list[dict[str, Any]], known: list[dict[str, Any]]
) -> dict[str, str] | None:
    """The grouped answer: the time of every column of the card, the researcher's exceptions
    included (a typed line may name any column the timeline holds, ``known``, not only the
    ``items`` the card listed); None when nothing is confirmed. Only the researcher confirms: an
    agent's answer in an auto run never does."""
    if answer is None or answer.by != "researcher" or answer.option_id == TIME_LEAVE:
        return None
    tiers = {i["column"]: i["tier"] for i in items}
    if answer.option_id == TIME_ACCEPT:
        return tiers
    if (answer.option_id or "").startswith(TIME_SAY):
        owed = _owed_outcome(items)
        word = answer.option_id.removeprefix(TIME_SAY)
        return None if owed is None or word not in TIME_WORDS else {owed["column"]: word}
    typed, _ = _typed_times(answer.text or "", {i["column"] for i in known})
    return {**tiers, **typed} if typed else None


def _said_columns(answer: Any, known: list[dict[str, Any]], given: dict[str, str]) -> set[str]:
    """The columns the researcher named themselves, by the say option or a typed line: accepting
    the card names none."""
    if answer.by != "researcher" or answer.option_id in (TIME_ACCEPT, TIME_LEAVE):
        return set()
    if (answer.option_id or "").startswith(TIME_SAY):
        return set(given)
    return set(_typed_times(answer.text or "", {i["column"] for i in known})[0])


def _apply_times(
    ws: Workspace,
    items: list[dict[str, Any]],
    given: dict[str, str],
    answer: Any | None = None,
) -> None:
    """Write the times the researcher gave (``_apply``); a time other than the one proposed
    replaces it. An ``unknown`` they said or typed is kept as their "cannot tell", even when the
    stage proposed ``unknown`` too: it places nothing, so the order an agent argued stays in force
    (``in_force``), and the design stage does not ask the column again. An ``unknown`` that only
    comes with accepting the card is not their word and writes nothing."""
    proposed = {i["column"]: i["tier"] for i in items}
    edited = sorted(c for c, w in given.items() if w != proposed.get(c))
    said = _said_columns(answer, items, given) if answer is not None else set()
    kept = {c: w for c, w in given.items() if w in TIME_TIERS or c in edited or c in said}
    if kept:
        grouped = {"tiers": kept, "edited": edited}
        _apply(ws, {"kind": TIME_KIND, "column": next(iter(kept)), "answer": grouped}, answer)


def note_time_lines(text: str, columns: set[str]) -> str:
    """The lines of a free note that are written as times: ``column: word`` or
    ``word: column, column``. The rest of the note is about other things and is not echoed as a
    timing line that was not read."""
    kept = []
    for raw in re.split(r"[;\n]", text):
        part = _LINE_MARK.sub("", raw).strip()
        name, sep, word = part.partition(":")
        if not sep:
            name, sep, word = part.partition("=")
        name = name.strip()
        if sep and (name in columns or _group_times(name, word, columns) is not None):
            kept.append(part)
    return "\n".join(kept)


def read_note_times(ws: Workspace, note: str, answer: Any) -> bool:
    """The times the researcher set in a send-back note, read as the typed lines of the timing
    card are (``_typed_times``) and written as their answer, citing the gate they answered: the
    time of each column, a time other than the one proposed replacing it. Each line written as a
    time is echoed as applied or not read. A note with no such line, or an answer that is not the
    researcher's, changes nothing. True when a time was written."""
    timeline = derived.timeline_of(ws)
    if timeline is None or answer is None or answer.by != "researcher":
        return False
    exposure = time_reading.anchors(ws)[0]
    keys = {r["column"] for r in dictionary_of(ws) if r.get("role") == "key"}
    columns = {c for c in timeline.columns if c not in keys and c != exposure}
    lines = note_time_lines(note, columns)
    if not lines:
        return False
    given, echoes = _typed_times(lines, columns)
    for line in echoes:
        ws.note_decided(line)
    if not given:
        return False
    proposed = {
        c: str(timeline.columns[c].value) if timeline.columns[c].value in TIME_TIERS else "unknown"
        for c in given
    }
    edited = sorted(c for c, w in given.items() if w != proposed[c])
    now = datetime.now(UTC).date().isoformat()
    with under_answer(answer.ref("timing")):
        # every time here is one the researcher wrote, so each is kept as theirs, ``unknown`` too
        _apply(
            ws,
            {
                "kind": TIME_KIND,
                "column": next(iter(given)),
                "answer": {"tiers": given, "edited": edited},
            },
            answer,
        )
        _record(ws, _time_records(given), now, earlier=False, answer=answer)
    _close_time_requests(ws, columns, given)
    return True


#: What a request of the note that only set times was done by, as the researcher reads it.
SET_BY_NOTE = "the times your note set, recorded as your answer"


def _line_times(part: str, columns: set[str]) -> dict[str, str] | None:
    """The times one typed line sets (``column: word`` or ``word: column, column``); None when the
    line is not read as times."""
    name, sep, word = part.partition(":")
    if not sep:
        name, sep, word = part.partition("=")
    name = name.strip()
    if not sep:
        return None
    if name not in columns:
        return _group_times(name, word, columns)
    said = typed_words.canonical(typed_words.TIMES, _without_column(word, columns))
    return {name: said} if said is not None else None


def _close_time_requests(ws: Workspace, columns: set[str], given: dict[str, str]) -> None:
    """Close as done each open request of the note whose every line is a time code has just
    written as the researcher's: its record is the proof, and the agent has no tool that sets
    their times. A request with any other line stays open for the agent."""
    for request in requests.open_of(ws):
        parts = [
            p
            for p in (_LINE_MARK.sub("", x).strip() for x in re.split(r"[;\n]", request["quote"]))
            if p
        ]
        read = [_line_times(p, columns) for p in parts]
        if parts and all(
            t is not None and all(given.get(c) == w for c, w in t.items()) for t in read
        ):
            requests.close(ws, request["id"], SET_BY_NOTE)


def _time_records(given: dict[str, str]) -> list[dict[str, Any]]:
    return [{"kind": TIME_KIND, "column": c, "answer": {"tier": w}} for c, w in given.items()]


def ask_measurement_timing(
    ctx: RunContext,
    ws: Workspace,
    comparisons: dict[str, dict[str, Claim]],
    said: str,
) -> list[MeasurementTiming]:
    """Ask the outstanding comparisons together and store each relative to its reference."""
    held = [MeasurementTiming.model_validate(item) for item in ws.get(MEASUREMENT_TIMING) or []]
    present = policy_for(ctx.request).presence is not Presence.away
    found: dict[str, MeasurementTiming] = {}
    for reference, columns in comparisons.items():
        for prior in reversed(held):
            if (
                prior.reference == reference
                and columns.keys() <= prior.columns.keys()
                and (prior.asked or not present)
                and all(c.status == "unknown" or c == prior.columns[n] for n, c in columns.items())
            ):
                found[reference] = prior
                break
    pending = {ref: cols for ref, cols in comparisons.items() if ref not in found}
    if not pending:
        return [found[ref] for ref in comparisons]

    grouped = len(pending) > 1
    names = {
        (f"{column} @ {reference}" if grouped else column): (reference, column)
        for reference, columns in pending.items()
        for column in columns
    }
    answer = None
    if present:
        pairs = "\n".join(
            f"- {reference}: {', '.join(columns)}" for reference, columns in pending.items()
        )
        prompt = (
            f"{_RELATIVE_ASK}\n{pairs}\n{_RELATIVE_FORMAT_GROUPED if grouped else _RELATIVE_FORMAT}"
        )
        options = [
            AskOption(id="timing_unknown", label="Timing unknown"),
            AskOption(id="timing_needs_documentation", label="Need the source documentation"),
        ]
        evidence = "\n".join(
            f'{name}: "{evidence.quote}" ({evidence.locator})'
            for name, (reference, column) in names.items()
            if (evidence := pending[reference][column].evidence) is not None
        )
        background = "\n".join(part for part in (prompt, evidence) if part)
        question = (
            with_background("\n\n".join(filter(None, (prompt, said))), evidence)
            if grouped
            else agent_question(said, background)
            if said
            else agent_question(prompt, evidence)
            if evidence
            else prompt
        )
        answer = ctx.ask(
            question,
            options,
            options[0].id,
            _TIME_WHY,
            header=TIME_HEADER,
            action=TIME_ACTION,
            counted=False,
            **({"preserve_prompt": True} if grouped else agent_words(ws, said, background)),
        )
    answers = {}
    if answer is not None and answer.by == "researcher":
        answers, echoes = _typed_times(answer.text, set(names))
        for line in echoes:
            ws.note_decided(line)
        if answer.option_id == "timing_unknown":
            answers = dict.fromkeys(names, "unknown")
    updated = {reference: dict(columns) for reference, columns in pending.items()}
    for name, tier in answers.items():
        reference, column = names[name]
        updated[reference][column] = (
            Claim(source="researcher", status="unknown")
            if tier == "unknown"
            else Claim(source="researcher", status="confirmed", value=tier)
        )
    ref = answer.ref("timing") if answer is not None and answers else None
    timings = [
        MeasurementTiming(
            reference=reference,
            columns=columns,
            asked=answer is not None and (answer.by == "researcher" or bool(answer.gate_id)),
            question=said,
            answer_ref=ref,
        )
        for reference, columns in updated.items()
    ]
    entries = [item.model_dump(mode="json") for item in [*held, *timings]]
    if ref:
        put(ws, MEASUREMENT_TIMING, entries, Actor.user, answer_ref=ref)
        for name, tier in answers.items():
            reference, column = names[name]
            ledger.relative_time(ws, column, reference, tier, answer)
    else:
        put(ws, MEASUREMENT_TIMING, entries, Actor.agent)
    found.update((timing.reference, timing) for timing in timings)
    return [found[ref] for ref in comparisons]


def ask_timing(ctx: Any, ws: Workspace, said: str = "", chosen: tuple[str, ...] = ()) -> None:
    """Settle when each column was recorded, after the stage dated the columns: reuse the times
    the researcher gave on this same file in an earlier run, then put the grouped card once for
    the columns left, and write the answer as the researcher's records, kept with the file's
    sha256 (``_record``), so a later run on the same file asks nothing and a run on another file
    asks again. A researcher who is away is asked nothing; leaving the proposals, an agent's
    answer and typed exceptions code cannot read confirm nothing, and the tiers stay proposals
    the design stage may ask. A run that asks only what it owes still puts the columns the agent
    ``chosen`` on the card: whether a column's time is worth the researcher's answer is the
    agent's judgement from what it read."""
    asked = set(recorded(ws)["asked"])
    items = [i for i in time_items(ws) if f"{TIME_KIND}:{i['column']}" not in asked]
    if not items:
        return
    now = datetime.now(UTC).date().isoformat()
    prior = _prior(ctx, ws)
    reused = []
    for i in items:
        item = {"kind": TIME_KIND, "column": i["column"], "answer": {"tier": i["tier"]}}
        found = _reusable(item, prior.get(_time_key(i)))
        if found is not None and found["answer"].get("tier") in TIME_WORDS:
            reused.append(found)
    if reused:
        _record(ws, reused, now, earlier=True)
        _apply_times(ws, items, {r["column"]: r["answer"]["tier"] for r in reused})
    done = {r["column"] for r in reused}
    left = [i for i in items if i["column"] not in done]
    decided: list[dict[str, Any]] = []
    if left and owed(ctx):
        decided, left = _decide_times(ws, left)
        picked = [i for i in decided if i["column"] in chosen]
        decided = [i for i in decided if i not in picked]
        left = [*left, *picked]
    if left and policy_for(ctx.request).presence is not Presence.away:
        _ask_times(ctx, ws, left, now, items, said, bool(chosen))
    else:
        left = []
    # written after the answer: a run that stops before puts the same card again and gets the
    # stored answer, never a second question
    held = recorded(ws)
    keys = [_time_key(i) for i in items if i["column"] in done or i in left or i in decided]
    put(ws, OBJECT, {**held, "asked": [*held["asked"], *keys]}, Actor.code)


def _decide_times(
    ws: Workspace, items: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Only the exposure and the outcome with no time the documents give are the researcher's to
    say (they decide what the comparison means). Every other column keeps the stage's proposal
    unconfirmed, and one the documents leave open is written as a ``column_time`` of ``unknown``;
    one line says so. Returns the columns decided and the columns still owed."""
    owed_items = [i for i in items if i["tier"] == "unknown" and i["end"]]
    rest = [i for i in items if i not in owed_items]
    open_ = [i["column"] for i in rest if i["tier"] == "unknown"]
    for column in open_:
        ledger.left_open(ws, column, "the documentation gives no passage that dates this column")
    if rest:
        said = []
        proposed = [i for i in rest if i["tier"] != "unknown"]
        cited = _placed([i for i in proposed if i["quote"]])
        uncited = _placed([i for i in proposed if not i["quote"]])
        if cited:
            said.append(
                f"the documents' own passages place {cited} (a proposal, not confirmed by you)"
            )
        if uncited:
            said.append(
                f"the stage's own reading places {uncited}, with no document passage behind it "
                "(a proposal, not confirmed by you)"
            )
        if open_:
            said.append(f"no document passage dates {short_list(open_)}, so the time stays a limit")
        ws.note_decided(
            f"Timing: {'; '.join(said)}. To set a time yourself, write a line in your note such as "
            '"Column: before" (or concurrent, after, unknown), or "before: Column A, Column B".'
        )
    return rest, owed_items


_PLACED_AT = {
    "before": "before the exposure",
    "concurrent": "at the same time as the exposure",
    "after": "after the exposure",
}


def _placed(items: list[dict[str, Any]]) -> str:
    """The columns of each proposed time, one group per time: "A, B and 9 more before the
    exposure, and C after the exposure"."""
    groups = [
        f"{short_list([i['column'] for i in members])} {words}"
        for tier, words in _PLACED_AT.items()
        if (members := [i for i in items if i["tier"] == tier])
    ]
    return ", and ".join(groups)


def _time_key(item: dict[str, Any]) -> str:
    return f"{TIME_KIND}:{item['column']}"


def timing_open(ws: Workspace) -> list[str]:
    """The columns whose time the researcher has not been asked about yet."""
    asked = set(recorded(ws)["asked"])
    return [i["column"] for i in time_items(ws) if _time_key(i) not in asked]


def floor_open(ws: Workspace) -> list[str]:
    """The outcomes with 0s that may be missing values and that the researcher has not been asked
    about yet."""
    asked = set(recorded(ws)["asked"])
    return [
        i["column"]
        for i in outcome_floor.due(ws)
        if f"{outcome_floor.KIND}:{i['column']}" not in asked
    ]


def _ask_times(
    ctx: Any,
    ws: Workspace,
    items: list[dict[str, Any]],
    now: str,
    known: list[dict[str, Any]],
    said: str = "",
    force: bool = False,
) -> None:
    """Ask the outcome's order against the exposure first and alone (three answers, the most
    ``ctx.ask`` takes), then put the grouped card for the other columns when one holds a proposal
    (accept or leave). A typed line may name any column of ``known``; each line is echoed as
    applied or not read. Both questions are put before either answer is written, so a rerun of
    the step sees the same columns and reads both stored answers."""
    exposure = time_reading.anchors(ws)[0]
    owed_item = _owed_outcome(items) if exposure else None
    rest = [i for i in items if i is not owed_item]
    cards = []
    if owed_item is not None and exposure:
        options = _owed_options()
        # the agent's own words, with the facts of the card after them, when it asked
        question = (
            agent_question(said, _time_line(owed_item))
            if said
            else _owed_question(owed_item, exposure)
        )
        # "unknown" comes first: the default answer places nothing
        cards.append((question, options, options[0], [owed_item], _OWED_WHY))
    if rest and (force or _proposed_any(rest)):
        options = _time_options()
        asked = agent_question(said, "\n\n".join(_time_groups(rest))) if said else None
        cards.append(
            (asked or _time_question(rest, exposure), options, options[-1], rest, _TIME_WHY)
        )
    answers = [
        ctx.ask(
            question,
            options,
            # the default confirms nothing in the researcher's name: unknown, or leave as proposals
            default.id,
            why,
            header=TIME_HEADER,
            action=TIME_ACTION,
            counted=False,  # code asks it, not the agent, so it spends none of the agent's asks
            data=time_data(members, exposure),
            **agent_words(ws, said, "\n".join(_time_line(i) for i in members)),
        )
        for question, options, default, members, why in cards
    ]
    for (question, options, fallback, members, _), answer in zip(cards, answers, strict=True):
        _write_time_answer(ctx, ws, question, options, fallback, members, answer, now, known)


def _write_time_answer(
    ctx: Any,
    ws: Workspace,
    question: str,
    options: list[AskOption],
    fallback: AskOption,
    items: list[dict[str, Any]],
    answer: Any,
    now: str,
    known: list[dict[str, Any]],
) -> None:
    given = _time_answer(answer, items, known)
    typed = (
        answer.by == "researcher"
        and answer.option_id not in (TIME_ACCEPT, TIME_LEAVE)
        and not (answer.option_id or "").startswith(TIME_SAY)
    )
    if typed:
        for line in _typed_times(answer.text or "", {i["column"] for i in known})[1]:
            ws.note_decided(line)
    if given is not None:
        with under_answer(answer.ref("timing")):
            _apply_times(ws, known, given, answer)
            _record(ws, _time_records(given), now, earlier=False, answer=answer)
    elif typed:
        why = "no typed line named a column of the timeline and a time word"
        ctx.assume(question, [o.label for o in options], fallback.label, why)
