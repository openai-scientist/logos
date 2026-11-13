"""The answers that only confirm what the stage suggests: that a word read as missing means no
answer in a column, that a key column means what its row says, that ordered labels take the numbers
proposed for them. Code asks them on cards of a few lines instead of one question each, and records
every answer with the sha256 of the primary file, so a later run of the project on the same file
reuses it and a run on another file asks again."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from logos_contract.artifacts import PRIOR_CONFIRMATIONS_PARAM
from logos_contract.handoff_dataset import Confirmation
from logos_engine.context import AskOption
from logos_engine.harness import Actor, Workspace
from logos_engine.harness.loop import wait_for_derived

from logos_dataset import orders, screen, words
from logos_dataset.workspace import PRIMARY, dictionary_of, put, short_list, sources_of

OBJECT = "confirmations"
HEADER = "Confirm"
KEEP_ALL = "keep_all"
ONE_BY_ONE = "one_by_one"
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
    to the tool that asks it alone."""
    items = pending(ws)
    if not items:
        return
    wait_for_derived((screen.DERIVED,))  # an answer applied here changes what a screening reads
    now = datetime.now(UTC).date().isoformat()
    prior = _prior(ctx, ws)
    reused = [r for i in items if (r := _reusable(i, prior.get(_key(i)))) is not None]
    for item in reused:
        _apply(ws, item)
    if reused:
        _record(ws, reused, now, earlier=True)
    asked = set(recorded(ws)["asked"])
    left = [i for i in pending(ws) if _key(i) not in asked]
    if len(left) < GROUP_MIN:
        return
    for card in _cards(left):
        _ask_card(ctx, ws, card, now)


def _ask_card(
    ctx: Any, ws: Workspace, card: list[tuple[str, list[dict[str, Any]]]], now: str
) -> None:
    left = [m for _, members in card for m in members]
    _mark_asked(ws, left)
    _finish_card(ws, left, _put_card(ctx, card), now)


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
    wait_for_derived((screen.DERIVED,))  # an answer applied here changes what a screening reads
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
