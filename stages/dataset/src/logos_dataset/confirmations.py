"""The answers that only confirm what the stage suggests: that a word read as missing means no
answer in a column, that a key column means what its row says, that ordered labels take the numbers
proposed for them. Code asks them on one card instead of one question each, and records every
answer with the sha256 of the primary file, so a later run of the project on the same file reuses
it and a run on another file asks again."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from logos_contract.artifacts import PRIOR_CONFIRMATIONS_PARAM
from logos_contract.handoff_dataset import Confirmation
from logos_engine.context import AskOption
from logos_engine.harness import Actor, Workspace

from logos_dataset import orders, words
from logos_dataset.workspace import PRIMARY, dictionary_of, put, sources_of

OBJECT = "confirmations"
HEADER = "Confirm"
KEEP_ALL = "keep_all"
ONE_BY_ONE = "one_by_one"
#: Fewer agree-only questions than this are asked by their own tools.
GROUP_MIN = 2


def _sha(ws: Workspace) -> str:
    return next((s["sha256"] for s in sources_of(ws) if s["id"] == PRIMARY), "")


def pending(ws: Workspace) -> list[dict[str, Any]]:
    """Every suggestion still waiting for the researcher's yes: kind, column, the answer a yes
    gives and the line the card shows."""
    found: list[dict[str, Any]] = []
    for anomaly, columns in words.open_words(ws):
        word = anomaly["levels"][0]
        found += [
            {
                "kind": "na_word",
                "column": c,
                "answer": {"word": word, "answer": "missing"},
                "line": f"{c}: the word {word!r} means no answer, and its cells stay empty",
            }
            for c in columns
        ]
    for row in dictionary_of(ws):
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


def settle(ctx: Any, ws: Workspace) -> None:
    """Reuse the answers an earlier run gave on the same file for the same suggestion; then, when
    at least ``GROUP_MIN`` suggestions not asked before still wait, ask them on one card. Keeping
    them all applies every answer; one by one leaves each to the tool that asks it alone."""
    items = pending(ws)
    if not items:
        return
    now = datetime.now(UTC).date().isoformat()
    prior = _prior(ctx, ws)
    reused = []
    for item in items:
        given = prior.get(_key(item))
        if given is not None and given["answer"] == item["answer"]:
            _apply(ws, item)
            reused.append({**item, "at": given["at"]})
    if reused:
        _record(ws, reused, now, earlier=True)
    asked = set(recorded(ws)["asked"])
    left = [i for i in pending(ws) if _key(i) not in asked]
    if len(left) < GROUP_MIN:
        return
    held = recorded(ws)
    put(ws, OBJECT, {**held, "asked": [*held["asked"], *(_key(i) for i in left)]}, Actor.code)
    answer = ctx.ask(
        "Keep these readings of your data? Each one only confirms what the stage suggests:\n"
        + "\n".join(f"- {i['line']}" for i in left),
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
    )
    if answer.option_id == KEEP_ALL and answer.by == "researcher":
        for item in left:
            _apply(ws, item)
        _record(ws, left, now, earlier=False)


def snapshot(ws: Workspace) -> list[Confirmation]:
    return [Confirmation.model_validate(a) for a in recorded(ws)["answers"]]


def lines(ws: Workspace) -> list[str]:
    """One line per answer for the data card, naming an answer an earlier run gave."""
    out = []
    for a in snapshot(ws):
        where = f"confirmed at an earlier run on the same file, {a.at}" if a.earlier else a.at
        out.append(f"- {a.kind.replace('_', ' ')} of {a.column}: {where}")
    return out
