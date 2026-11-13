"""The answers that only confirm what the stage suggests: that a word read as missing means no
answer in a column, that a key column means what its row says, that ordered labels take the numbers
proposed for them. Code asks them on cards of a few lines instead of one question each, and records
every answer with the sha256 of the primary file, so a later run of the project on the same file
reuses it and a run on another file asks again.

One more answer is asked on its own question: whether the labels of a column have the order a model
proposed. The order is only a proposal, and code asks it when it would change how far a pair can
carry a claim: read as ordinal levels, the pair may reach a ceiling that nominal labels cannot."""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import Any

from logos_contract.actions import Presence
from logos_contract.artifacts import PRIOR_CONFIRMATIONS_PARAM
from logos_contract.handoff_dataset import Confirmation
from logos_engine.context import AskOption
from logos_engine.harness import Actor, Workspace
from logos_engine.harness.loop import wait_for_derived
from logos_engine.harness.permissions import policy_for

from logos_dataset import derived, orders, screen, words
from logos_dataset.data.pair_fitness import pair_fitness, pairs_of
from logos_dataset.workspace import (
    PRIMARY,
    dictionary_of,
    limits_of,
    put,
    question_columns,
    short_list,
    sources_of,
)

OBJECT = "confirmations"
HEADER = "Confirm"
KEEP_ALL = "keep_all"
ONE_BY_ONE = "one_by_one"
#: The kind of the answer about the order of a column's labels, and the options of its question.
ORDER_KIND = "column_order"
ORDER_HEADER = "Order"
ORDER_YES = "order_yes"
ORDER_NO = "order_no"
#: The workspace object that keeps the order a model sent for a column when it described it:
#: ``{column: labels lowest first}``.
ORDER_PROPOSALS = "order_proposals"
#: Fewer agree-only questions than this are asked by their own tools.
GROUP_MIN = 2
#: The lines of one card: more go on the next card, so no card is a long list.
MAX_LINES = 4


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


def _apply(ws: Workspace, item: dict[str, Any]) -> None:
    """What the researcher's yes does, the same as the tool that asks it alone."""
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
            words.close_columns(ws, held, [item["column"]], confirmed=True, actor=Actor.user)
    elif item["kind"] == "key_meaning":
        rows = []
        for row in dictionary_of(ws):
            if row["column"] == item["column"]:
                row = {
                    **row,
                    "meaning": item["answer"]["meaning"],
                    "key_confirmed": True,
                    "source_marks": {**row["source_marks"], "meaning": "researcher"},
                }
            rows.append(row)
        put(ws, "dictionary", rows, Actor.user)
    else:
        orders.confirm(ws, item["column"])


def _record(ws: Workspace, items: list[dict[str, Any]], at: str, earlier: bool) -> None:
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
        ).model_dump(mode="json")
        for i in items
    ]
    put(ws, OBJECT, {**held, "answers": [*held["answers"], *new]}, Actor.user)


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
    keeps the meaning the researcher confirmed, whatever words a model wrote this time; any other
    answer counts only when it says the same."""
    if given is None:
        return None
    if item["kind"] == "key_meaning":
        return {**item, "answer": given["answer"], "at": given["at"]}
    return {**item, "at": given["at"]} if given["answer"] == item["answer"] else None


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
        counted=False,  # code asks the cards, not the agent, so they spend none of its questions
    )


def _finish_card(ws: Workspace, left: list[dict[str, Any]], answer: Any, now: str) -> None:
    if answer.option_id == KEEP_ALL and answer.by == "researcher":
        for item in left:
            _apply(ws, item)
        _record(ws, left, now, earlier=False)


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
    kept = any(a.option_id == KEEP_ALL and a.by == "researcher" for _, a in early.cards)
    if early.reused or kept:
        # an answer applied here changes what a screening reads; a card left to its own question
        # writes only that it was asked, which no screening reads
        wait_for_derived((screen.DERIVED,))
    for item in early.reused:
        _apply(ws, item)
    if early.reused:
        _record(ws, early.reused, early.now, earlier=True)
    for card, answer in early.cards:
        left = [m for _, members in card for m in members]
        _mark_asked(ws, left)
        _finish_card(ws, left, answer, early.now)


def snapshot(ws: Workspace) -> list[Confirmation]:
    return [Confirmation.model_validate(a) for a in recorded(ws)["answers"]]


def lines(ws: Workspace) -> list[str]:
    """One line per answer for the data card, naming an answer an earlier run gave."""
    out = []
    for a in snapshot(ws):
        where = f"confirmed at an earlier run on the same file, {a.at}" if a.earlier else a.at
        out.append(f"- {a.kind.replace('_', ' ')} of {a.column}: {where}")
    return out


# -- the order of a column's labels ----------------------------------------------------------


def proposed_orders(ws: Workspace) -> dict[str, list[str]]:
    """The labels of each column lowest first, as a model proposed them: the order it sent when it
    described the column, replaced by the coding of its ordered labels when there is one."""
    found = {c: list(labels) for c, labels in (ws.get(ORDER_PROPOSALS) or {}).items()}
    for column, entry in orders.encodings(ws).items():
        found[column] = [x["label"] for x in entry["labels"]]
    return found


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
        if entry["status"] == "confirmed"
    }
    found = dict(coded)  # a coding confirmed with no record of the answer still counts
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
    open_columns = [c for c in question_columns(ws) if c in proposals and c not in settled]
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
        held = recorded(ws)
        asked = [*held["asked"], f"{ORDER_KIND}:{column}"]
        put(ws, OBJECT, {**held, "asked": asked}, Actor.code)
        if kept is not None:
            _record(ws, [{"kind": ORDER_KIND, "column": column, "answer": kept}], at, reused)


def _put_order(ctx: Any, question: str, options: list[AskOption]) -> Any:
    return ctx.ask(
        question,
        options,
        ORDER_YES,
        "only you can say whether these labels have an order; without an answer they stay "
        "unordered categories and the claim ceiling stays where it is",
        header=ORDER_HEADER,
        counted=False,  # code asks it, not the agent, so it spends none of the agent's questions
    )
