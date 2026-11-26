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

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from typing import Any

from logos_contract.actions import Presence
from logos_contract.artifacts import PRIOR_CONFIRMATIONS_PARAM
from logos_contract.handoff_dataset import TIME_TIERS, Confirmation
from logos_contract.handoff_decisions import COLUMN_TIME
from logos_engine import typed_words
from logos_engine.context import AskOption
from logos_engine.harness import Actor, Workspace, owed
from logos_engine.harness.checkpoint import FRAME_LABELS
from logos_engine.harness.checkpoint import frame as frame_of
from logos_engine.harness.loop import wait_for_derived
from logos_engine.harness.permissions import policy_for
from logos_engine.i18n import add_words

from logos_dataset import derived, ledger, orders, outcome_floor, screen, time_reading, words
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
    elif item["kind"] == TIME_KIND:
        # one grouped answer: every tier on the card, the researcher's exceptions included
        tiers, edited = item["answer"]["tiers"], set(item["answer"].get("edited") or [])
        rows = []
        for row in dictionary_of(ws):
            tier = tiers.get(row["column"])
            if tier is not None:
                marks = {**(row.get("source_marks") or {}), "time_axis": "researcher"}
                row = {**row, "time_axis": tier, "source_marks": marks}
                if row["column"] in edited:
                    row.pop("time_claim", None)  # the passage shown backed another tier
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
    keeps the meaning the researcher confirmed, and a column the time they confirmed, whatever a
    model wrote this time; any other answer counts only when it says the same."""
    if given is None:
        return None
    if item["kind"] in ("key_meaning", TIME_KIND):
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


# -- the 0s of an outcome ----------------------------------------------------------------------


#: The lines of the zeros question, each with the words the researcher reads in Vietnamese when no
#: rewrite of the question passes. ``{column}``, ``{counted}`` and ``{earlier}`` are the item's.
_FLOOR_LINES = (
    (
        "Is the 0 in {column} a real lowest score, or a value nobody measured?",
        "số 0 ở cột {column} là điểm thấp nhất thật, hay là giá trị chưa ai đo?",
    ),
    (
        "{column} is 0 on {counted} where {earlier}, measured earlier, is above 0; the other rows "
        "stay sealed and are not read until the lock. The table keeps every value either way, "
        "because an outcome keeps its values.",
        "{column} bằng 0 ở {counted}, trong khi {earlier}, đo trước đó, lớn hơn 0; các dòng còn "
        "lại được niêm phong và không được đọc cho tới khi khóa. Bảng giữ nguyên mọi giá trị "
        "trong cả hai cách đọc, vì một kết quả đo luôn giữ giá trị của nó.",
    ),
    (
        "Keep them as real scores unless you know a person with a 0 left before the last measure.",
        "Hãy giữ chúng là điểm thật, trừ khi bạn biết người có số 0 đã rời đi trước lần đo cuối.",
    ),
    (
        "If you read them as missing, the main analysis leaves those rows out, a second analysis "
        "reads them back in, and the claim says so.",
        "Nếu bạn đọc chúng là giá trị thiếu, phân tích chính bỏ các dòng đó ra, một phân tích "
        "thứ hai đọc chúng trở lại, và kết luận sẽ nói rõ điều này.",
    ),
    (
        "A 0 may be a real lowest score, or a value nobody measured (a person who left before the "
        "last measure). Code cannot tell which; you can.",
        "Số 0 có thể là điểm thấp nhất thật, hoặc là giá trị chưa ai đo (người đã rời đi trước "
        "lần đo cuối). Máy không phân biệt được; chỉ bạn biết.",
    ),
)
_FLOOR_OPTIONS_VI = {
    "Keep: they are real scores (recommended)": "Giữ: đó là điểm thật (khuyến nghị)",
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
}
_FLOOR_WHY = (
    "only you know whether a person with a 0 sat the last measure; without an answer the 0s "
    "stay as real scores, the limit stays and the analysis is also run without them"
)
_FLOOR_WHY_VI = (
    "chỉ bạn biết người có số 0 có dự lần đo cuối hay không; nếu không có câu trả lời, các số 0 "
    "vẫn là điểm thật, giới hạn được giữ và phân tích cũng được chạy thêm không có chúng"
)


def _floor_pattern(template: str, label: str) -> re.Pattern[str]:
    """The line ``label: template`` as written, with each placeholder as a group to read."""
    text = re.escape(f"{label}: {template}")
    for name in ("column", "counted", "earlier"):
        text = text.replace(re.escape("{" + name + "}"), f"(?P<{name}>.+?)")
    return re.compile(f"^{text}$", re.M)


def _floor_said(vi: str, label: str) -> Callable[[re.Match[str]], str]:
    def said(m: re.Match[str]) -> str:
        found = m.groupdict()
        if "counted" in found:
            rows = re.fullmatch(r"(\d+) of (\d+) rows of the exploration part", found["counted"])
            found["counted"] = (
                f"{rows[1]} trên {rows[2]} dòng của phần khám phá"
                if rows
                else "một số dòng của phần khám phá"
            )
        if "earlier" in found:
            found["earlier"] = found["earlier"].replace(" and ", " và ")
        return f"{label}: {vi.format(**found)}"

    return said


def _floor_question(item: dict[str, Any]) -> str:
    found = {
        "column": item["column"],
        "counted": outcome_floor.counted(item),
        "earlier": " and ".join(item["earlier"]),
    }
    lines = (english.format(**found) for english, _ in _FLOOR_LINES)
    return frame_of(*lines)


add_words(
    "vi",
    phrases={**_FLOOR_OPTIONS_VI, _FLOOR_WHY: _FLOOR_WHY_VI},
    anchored=[
        (_floor_pattern(english, label), _floor_said(vi, label))
        for (english, vi), label in zip(_FLOOR_LINES, FRAME_LABELS, strict=True)
    ],
    headers={FLOOR_HEADER: "Số 0"},
)


def _floor_options() -> list[AskOption]:
    return [
        AskOption(
            id=outcome_floor.KEEP,
            label="Keep: they are real scores (recommended)",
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
        question, options = said or _floor_question(item), _floor_options()
        prior = _prior(ctx, ws).get(key)
        kept = None if prior is None else _floor_answer_of(prior["answer"], earlier)
        reused = kept is not None
        at = prior["at"] if reused else datetime.now(UTC).date().isoformat()
        if not reused:
            away = policy_for(ctx.request).presence is Presence.away
            answer = None if away else _put_floor(ctx, question, options, agent_words(ws, said))
            kept = _floor_answer(answer, earlier)
            if kept is None and (answer is None or answer.by == "researcher"):
                why = "the researcher is away" if answer is None else "the answer chose neither"
                ctx.assume(question, [o.label for o in options], "keep the rows as real 0s", why)
        held = recorded(ws)
        put(ws, OBJECT, {**held, "asked": [*held["asked"], key]}, Actor.code)
        if kept is not None:
            _record(
                ws, [{"kind": outcome_floor.KIND, "column": column, "answer": kept}], at, reused
            )


def _floor_answer_of(given: dict[str, Any], earlier: list[str]) -> dict[str, Any] | None:
    """The answer an earlier run gave on this file, when it names one of the two readings."""
    status = given.get("status")
    if status in (outcome_floor.KEEP, outcome_floor.EXCLUDE):
        return {"status": status, "earlier": earlier}
    return None


def agent_words(ws: Workspace, said: str, block: str = "") -> dict[str, Any]:
    """The arguments of ``ctx.ask`` for a question the agent wrote: it goes to the gate as written,
    and every number in it must be a value of the workspace or of ``block``, the facts code adds
    after the agent's words (S1). Nothing for a question code wrote."""
    if not said:
        return {}
    held = [json.dumps(ws.get(n), ensure_ascii=False, default=str) for n in ws.names()]
    return {"held": [*held, block], "as_written": True}


def _put_floor(ctx: Any, question: str, options: list[AskOption], words: dict[str, Any]) -> Any:
    return ctx.ask(
        question,
        options,
        outcome_floor.KEEP,
        _FLOOR_WHY,
        header=FLOOR_HEADER,
        counted=False,  # code asks it, not the agent, so it spends none of the agent's questions
        **words,
    )


# -- when each column was recorded ------------------------------------------------------------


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


def _time_question(items: list[dict[str, Any]], exposure: str | None) -> str:
    """The card: what the stage read, what the answer changes, then the tiers in groups. Every
    time is said relative to the exposure, which it names."""
    reference = f"the time of {exposure}" if exposure else "the time of the exposure"
    groups = _time_groups(items)
    example = f"{items[0]['column']}: after"
    several = len(items) > 1  # "each column below" only when the card lists more than one
    closing = (
        "Accept them all, or choose to type the answer and write only the columns to change"
        if _proposed_any(items)
        else "Choose an answer, or choose to type it and write only the columns to change"
    )
    return (
        f"When was {'each column' if several else 'the column'} recorded, "
        f"relative to {reference}? The stage read the documentation of your data and proposes a "
        f"time for {'each column' if several else 'the column'} below, with the passage "
        "it rests on; where a passage dates a column, a second reading of it checked the time. "
        "Nothing is confirmed until you say so.\n"
        "What your answer changes: a column you place before or after the exposure is not asked "
        "again in the design stage, the plan adjusts only for columns recorded before the "
        "exposure, and the paper can state when each column was known.\n\n"
        + "\n\n".join(groups)
        + f'\n\n{closing}, one "column: before, concurrent, after or unknown" per line or after a '
        f'";" (for example "{example}"); every column you do not name is '
        f"{'accepted as shown' if _proposed_any(items) else 'left as it is'}."
    )


def _owed_outcome(items: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The outcome with no time the documents give: the one column the researcher decides."""
    return next((i for i in items if i["end"] and i["tier"] == "unknown"), None)


def _proposed_any(items: list[dict[str, Any]]) -> bool:
    """Whether some item holds a time the stage proposes, so that accepting all confirms one."""
    return any(i["tier"] != "unknown" for i in items)


_OWED_OPTIONS = {
    "after": ("After the exposure", "Confirms the time of the outcome as yours."),
    "before": ("Before the exposure", "Confirms the time of the outcome as yours."),
    "unknown": (
        "Not known: it stays unplaced",
        "Nothing is placed; the time of the outcome stays a limit.",
    ),
}
_OWED_WHY = (
    "only you know when the outcome was recorded; it decides what the comparison means, and the "
    "design stage reads your answer instead of asking again"
)
_TIME_WHY = (
    "only you know how and when each column was recorded; the design stage reads your "
    "answer instead of asking each column again"
)
_TIME_ACCEPT_LABEL = "Accept all (recommended)"
_TIME_ACCEPT_WHAT = "Every time shown is confirmed as yours at once."
_TIME_LEAVE_LABEL = "Leave them as proposals"
_TIME_LEAVE_WHAT = "Nothing is confirmed; the design stage asks only the columns its plan needs."

add_words(
    "vi",
    phrases={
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
        _TIME_ACCEPT_LABEL: "Chấp nhận tất cả (khuyến nghị)",
        _TIME_ACCEPT_WHAT: "Mọi thời điểm được nêu đều được xác nhận là của bạn cùng một lúc.",
        _TIME_LEAVE_LABEL: "Giữ làm đề xuất",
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


def _typed_times(text: str, columns: set[str]) -> tuple[dict[str, str], list[str]]:
    """The exceptions the researcher typed (``column: word`` split at ``;`` or a new line), read
    one line at a time against ``columns``: the times of the lines that are valid and, for every
    line, the decided line that says it was applied or why it was not read. A line that is not
    valid never voids the others."""
    found: dict[str, str] = {}
    echoes: list[str] = []
    for part in (p.strip() for p in re.split(r"[;\n]", text)):
        if not part:
            continue
        name, sep, word = part.partition(":")
        if not sep:
            name, sep, word = part.partition("=")
        name = name.strip()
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


def _apply_times(ws: Workspace, items: list[dict[str, Any]], given: dict[str, str]) -> None:
    """Write the times the researcher gave (``_apply``); a time other than the one proposed
    replaces it. An ``unknown`` they typed is kept as their "cannot tell": it places nothing, so
    the order an agent argued stays in force (``in_force``), and the design stage does not ask the
    column again. An ``unknown`` that only agrees with the proposal writes nothing."""
    proposed = {i["column"]: i["tier"] for i in items}
    edited = sorted(c for c, w in given.items() if w != proposed.get(c))
    kept = {c: w for c, w in given.items() if w in TIME_TIERS or c in edited}
    if kept:
        answer = {"tiers": kept, "edited": edited}
        _apply(ws, {"kind": TIME_KIND, "column": next(iter(kept)), "answer": answer})


def _time_records(given: dict[str, str]) -> list[dict[str, Any]]:
    return [{"kind": TIME_KIND, "column": c, "answer": {"tier": w}} for c, w in given.items()]


def ask_timing(ctx: Any, ws: Workspace, said: str = "") -> None:
    """Settle when each column was recorded, after the stage dated the columns: reuse the times
    the researcher gave on this same file in an earlier run, then put the grouped card once for
    the columns left, and write the answer as the researcher's records, kept with the file's
    sha256 (``_record``), so a later run on the same file asks nothing and a run on another file
    asks again. A researcher who is away is asked nothing; leaving the proposals, an agent's
    answer and typed exceptions code cannot read confirm nothing, and the tiers stay proposals
    the design stage may ask."""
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
        _apply_times(ws, items, {r["column"]: r["answer"]["tier"] for r in reused})
        _record(ws, reused, now, earlier=True)
    done = {r["column"] for r in reused}
    left = [i for i in items if i["column"] not in done]
    decided: list[dict[str, Any]] = []
    if left and owed(ctx):
        decided, left = _decide_times(ws, left)
    if left and policy_for(ctx.request).presence is not Presence.away:
        _ask_times(ctx, ws, left, now, items, said)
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
        cited = [f"{i['column']} {i['tier']}" for i in proposed if i["quote"]]
        uncited = [f"{i['column']} {i['tier']}" for i in proposed if not i["quote"]]
        if cited:
            said.append(
                f"the documents' own passages place {short_list(cited)} (a proposal, not "
                "confirmed by you)"
            )
        if uncited:
            said.append(
                f"no document passage dates {short_list(uncited)}; the stage's own reading "
                "proposes it (not confirmed by you)"
            )
        if open_:
            said.append(f"no document passage dates {short_list(open_)}, so the time stays a limit")
        ws.note_decided(
            f"Timing: {'; '.join(said)}. To set a time yourself, name the column and before, "
            "concurrent, after or unknown in your note."
        )
    return rest, owed_items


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
            f"{said}\n\n{_time_line(owed_item)}" if said else _owed_question(owed_item, exposure)
        )
        cards.append((question, options, options[-1], [owed_item], _OWED_WHY))
    if rest and _proposed_any(rest):
        options = _time_options()
        asked = f"{said}\n\n" + "\n\n".join(_time_groups(rest)) if said else None
        cards.append(
            (asked or _time_question(rest, exposure), options, options[-1], rest, _TIME_WHY)
        )
    answers = [
        ctx.ask(
            question,
            options,
            options[0].id,
            why,
            header=TIME_HEADER,
            counted=False,  # code asks it, not the agent, so it spends none of the agent's asks
            **agent_words(ws, said, "\n".join(_time_line(i) for i in members)),
        )
        for question, options, _, members, why in cards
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
        _apply_times(ws, known, given)
        _record(ws, _time_records(given), now, earlier=False)
    elif typed:
        why = "no typed line named a column of the timeline and a time word"
        ctx.assume(question, [o.label for o in options], fallback.label, why)
