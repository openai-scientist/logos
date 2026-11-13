"""The suggestions that only need the researcher's yes are asked on one card; each answer is kept
with the sha256 of the file, so a later run on the same file reuses it and a run on another file
asks again."""

from __future__ import annotations

import io

import pandas as pd
import pytest
from logos_contract.artifacts import PRIOR_CONFIRMATIONS_PARAM
from logos_engine.context import Answer, AskLimitReached

from logos_dataset import confirmations, handoff, kinds, orders
from logos_dataset.workspace import dictionary_of, put
from tests.support import call, meanings, pair, prepared
from tests.unit.engine.test_orders import GOOD, LABELS


class Asker:
    """A researcher who picks ``option`` (or an agent, with ``by``), counting the cards. Like the
    engine, it refuses a counted question past ``limit`` in one step."""

    def __init__(self, option: str, by: str = "researcher", limit: int = 3):
        self.option, self.by, self.cards, self.limit, self.spent = option, by, [], limit, 0

    def __call__(self, question, options, recommended, why, *, header="", counted=True, **_):
        if counted and self.spent >= self.limit:
            raise AskLimitReached("limit reached")
        self.spent += counted
        self.cards.append({"question": question, "options": options, "header": header})
        label = next(o.label for o in options if o.id == self.option)
        return Answer(option_id=self.option, label=label, text="", by=self.by)


def _run(tmp_path, primary: bytes, prior=None):
    tmp_path.mkdir(parents=True, exist_ok=True)
    ctx, ws = prepared(tmp_path, primary=primary, fresh=True)
    if prior is not None:
        ctx.params = {**ctx.params, PRIOR_CONFIRMATIONS_PARAM: prior}
    meanings(ws)
    put(
        ws,
        "question_map",
        [
            {
                "requirement": "experience",
                "kind": "exposure",
                "coverage": "exact",
                "column": "YearsCodePro",
            }
        ],
    )
    kinds.store(ctx, ws, {"YearsCodePro": "ordered_labels"})
    assert call(ctx, ws, "encode_order", column="YearsCodePro", labels=GOOD)["check"] == "accepted"
    return ctx, ws


def _primary(extra_byte: bool = False) -> bytes:
    frame = pd.read_csv(io.BytesIO(pair.primary_csv()))
    frame["YearsCodePro"] = [LABELS[i % len(LABELS)] for i in range(len(frame))]
    body = frame.to_csv(index=False).encode()
    return body + b"\n" if extra_byte else body  # a blank line: same rows, another sha256


def _key_confirmed(ws) -> bool:
    return next(r for r in dictionary_of(ws) if r["column"] == "ResponseId")["key_confirmed"]


@pytest.fixture
def first(tmp_path):
    return _run(tmp_path, _primary())


def test_two_suggestions_are_asked_on_one_card_and_keep_all_confirms_both(first):
    ctx, ws = first
    assert {p["kind"] for p in confirmations.pending(ws)} == {"key_meaning", "order_coding"}
    ctx.ask = Asker(confirmations.KEEP_ALL)
    confirmations.settle(ctx, ws)
    (card,) = ctx.ask.cards
    assert card["header"] == confirmations.HEADER and len(card["header"]) <= 12
    assert "ResponseId" in card["question"] and "YearsCodePro" in card["question"]
    assert [o.id for o in card["options"]] == [confirmations.KEEP_ALL, confirmations.ONE_BY_ONE]
    assert _key_confirmed(ws)
    assert orders.encodings(ws)["YearsCodePro"]["status"] == "confirmed"
    assert confirmations.pending(ws) == []
    kept = handoff.build_snapshot(ws).confirmations
    sha = next(s["sha256"] for s in ws.get("sources") if s["id"] == "primary")
    assert {(c.kind, c.column, c.sha256, c.earlier) for c in kept} == {
        ("key_meaning", "ResponseId", sha, False),
        ("order_coding", "YearsCodePro", sha, False),
    }
    confirmations.settle(ctx, ws)
    assert len(ctx.ask.cards) == 1  # nothing is left to ask


def test_one_by_one_confirms_nothing_and_the_card_is_not_asked_again(first):
    ctx, ws = first
    ctx.ask = Asker(confirmations.ONE_BY_ONE)
    confirmations.settle(ctx, ws)
    confirmations.settle(ctx, ws)
    assert len(ctx.ask.cards) == 1
    assert not _key_confirmed(ws)
    assert orders.encodings(ws)["YearsCodePro"]["status"] == "proposed"
    assert handoff.build_snapshot(ws).confirmations == []


def test_an_answer_the_agent_picks_in_an_auto_run_confirms_nothing(first):
    ctx, ws = first
    ctx.ask = Asker(confirmations.KEEP_ALL, by="agent")
    confirmations.settle(ctx, ws)
    assert not _key_confirmed(ws) and confirmations.recorded(ws)["answers"] == []


def test_a_later_run_on_the_same_file_reuses_the_answers_and_asks_nothing(tmp_path, first):
    ctx, ws = first
    ctx.ask = Asker(confirmations.KEEP_ALL)
    confirmations.settle(ctx, ws)
    prior = [c.model_dump(mode="json") for c in handoff.build_snapshot(ws).confirmations]

    later_ctx, later = _run(tmp_path / "later", _primary(), prior)
    later_ctx.ask = Asker(confirmations.ONE_BY_ONE)
    confirmations.settle(later_ctx, later)
    assert later_ctx.ask.cards == []
    assert _key_confirmed(later)
    assert orders.encodings(later)["YearsCodePro"]["status"] == "confirmed"
    assert all(c.earlier for c in handoff.build_snapshot(later).confirmations)
    lines = confirmations.lines(later)
    assert len(lines) == 2 and all("earlier run on the same file" in x for x in lines)
    assert "earlier run on the same file" in handoff.build_data_card_markdown(later)


def test_a_file_with_one_more_byte_asks_again(tmp_path, first):
    ctx, ws = first
    ctx.ask = Asker(confirmations.KEEP_ALL)
    confirmations.settle(ctx, ws)
    prior = [c.model_dump(mode="json") for c in handoff.build_snapshot(ws).confirmations]

    other_ctx, other = _run(tmp_path / "other", _primary(extra_byte=True), prior)
    other_ctx.ask = Asker(confirmations.ONE_BY_ONE)
    confirmations.settle(other_ctx, other)
    assert len(other_ctx.ask.cards) == 1
    assert not _key_confirmed(other)


def test_a_single_suggestion_is_left_to_its_own_question(tmp_path):
    ctx, ws = prepared(tmp_path)
    meanings(ws)
    ctx.ask = Asker(confirmations.KEEP_ALL)
    assert [p["kind"] for p in confirmations.pending(ws)] == ["key_meaning"]
    confirmations.settle(ctx, ws)
    assert ctx.ask.cards == [] and not _key_confirmed(ws)


def test_a_key_is_not_asked_again_when_a_model_words_its_meaning_otherwise(tmp_path, first):
    ctx, ws = first
    ctx.ask = Asker(confirmations.KEEP_ALL)
    confirmations.settle(ctx, ws)
    prior = [c.model_dump(mode="json") for c in handoff.build_snapshot(ws).confirmations]
    confirmed = next(c["answer"]["meaning"] for c in prior if c["kind"] == "key_meaning")

    later_ctx, later = _run(tmp_path / "later", _primary(), prior)
    reworded = [
        {**r, "meaning": "a unique respondent id"} if r["column"] == "ResponseId" else r
        for r in dictionary_of(later)
    ]
    put(later, "dictionary", reworded)
    assert confirmed != "a unique respondent id"
    later_ctx.ask = Asker(confirmations.ONE_BY_ONE)
    confirmations.settle(later_ctx, later)
    assert later_ctx.ask.cards == []
    assert _key_confirmed(later)
    row = next(r for r in dictionary_of(later) if r["column"] == "ResponseId")
    assert row["meaning"] == confirmed  # the words the researcher confirmed, not the new ones


def _item(kind, column, answer, line):
    return {"kind": kind, "column": column, "answer": answer, "line": line}


def test_a_card_holds_at_most_four_lines_and_one_word_is_one_line(tmp_path, monkeypatch):
    ctx, ws = prepared(tmp_path)
    na = [
        _item("na_word", f"Q{i}", {"word": "NA", "answer": "missing"}, f"Q{i}: the word 'NA'")
        for i in range(25)
    ]
    keys = [_item("key_meaning", f"K{i}", {"meaning": "an id"}, f"K{i} is a key") for i in range(4)]
    monkeypatch.setattr(confirmations, "pending", lambda _ws: [*na, *keys])
    monkeypatch.setattr(confirmations, "_apply", lambda *_: None)
    ctx.ask = Asker(confirmations.KEEP_ALL)
    confirmations.settle(ctx, ws)
    shown = [[x for x in c["question"].splitlines() if x.startswith("- ")] for c in ctx.ask.cards]
    assert [len(lines) for lines in shown] == [4, 1]
    assert shown[0][0].startswith("- the word 'NA' means no answer in 25 columns (Q0, Q1")
    assert all(c["header"] == confirmations.HEADER for c in ctx.ask.cards)
    assert len(confirmations.recorded(ws)["answers"]) == 29  # every suggestion of both cards


def test_more_cards_than_the_agent_may_ask_are_all_asked_and_leave_its_questions(
    tmp_path, monkeypatch
):
    ctx, ws = prepared(tmp_path)
    keys = [
        _item("key_meaning", f"K{i}", {"meaning": "an id"}, f"K{i} is a key") for i in range(13)
    ]
    monkeypatch.setattr(confirmations, "pending", lambda _ws: keys)
    monkeypatch.setattr(confirmations, "_apply", lambda *_: None)
    ctx.ask = Asker(confirmations.KEEP_ALL, limit=3)
    confirmations.settle(ctx, ws)
    assert len(ctx.ask.cards) == 4 and ctx.ask.spent == 0
    assert len(confirmations.recorded(ws)["answers"]) == 13


def _order_of_card_and_wait(ctx, monkeypatch, option):
    """What happens in which order when ``settle`` runs: the card put to the researcher and the
    wait for the screening that an applied answer needs."""
    order: list[str] = []
    asker = Asker(option)

    def ask(*args, **kwargs):
        order.append("card")
        return asker(*args, **kwargs)

    ctx.ask = ask
    monkeypatch.setattr(confirmations, "wait_for_derived", lambda names: order.append("wait"))
    return order


def test_the_card_is_put_before_the_wait_for_the_screening_not_after(first, monkeypatch):
    ctx, ws = first
    order = _order_of_card_and_wait(ctx, monkeypatch, confirmations.KEEP_ALL)
    confirmations.settle(ctx, ws)
    # a person reads the card while the screening goes on; only writing the answer waits for it,
    # because a write makes the screening compute again
    assert order == ["card", "wait"]
    assert _key_confirmed(ws)


def test_a_card_whose_answer_writes_nothing_waits_for_no_screening(first, monkeypatch):
    ctx, ws = first
    order = _order_of_card_and_wait(ctx, monkeypatch, confirmations.ONE_BY_ONE)
    confirmations.settle(ctx, ws)
    assert order == ["card"]
    assert not _key_confirmed(ws)


class _Paused(Exception):
    """The run stopped while the card was open."""


def test_a_run_that_stops_at_the_open_card_asks_the_same_card_once_when_it_goes_on(first):
    ctx, ws = first

    def stop(*_args, **_kwargs):
        raise _Paused

    ctx.ask = stop
    with pytest.raises(_Paused):
        confirmations.settle(ctx, ws)
    assert confirmations.recorded(ws)["asked"] == []  # asking wrote nothing: the card is still due
    ctx.ask = Asker(confirmations.KEEP_ALL)
    confirmations.settle(ctx, ws)
    (card,) = ctx.ask.cards
    assert "ResponseId" in card["question"] and _key_confirmed(ws)
    confirmations.settle(ctx, ws)
    assert len(ctx.ask.cards) == 1  # never twice
