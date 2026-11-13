"""The researcher is asked once to confirm the order of a column's labels when the order decides a
pair's claim ceiling. A confirmed order reads the column as ordinal levels; no answer, a refusal or
an unusable answer leaves the labels unordered and the ceiling where it was."""

from __future__ import annotations

import io
from types import SimpleNamespace

import pandas as pd
import pytest
from logos_contract.artifacts import PRIOR_CONFIRMATIONS_PARAM
from logos_contract.runs import InteractionMode
from logos_engine.context import Answer

from logos_dataset import confirmations, derived, describe, handoff, screen
from logos_dataset.workspace import put
from tests.support import call, meanings, pair, prepared

#: Twenty-six ordered pay brackets, as the labels of one survey question.
BRACKETS = [f"${i * 1000}-{i * 1000 + 999}" for i in range(26)]
REMOTE = ["Remote", "Hybrid", "In-person"]


class Researcher:
    """A researcher who picks ``option`` (with ``text`` when it is ``other``), or an agent."""

    def __init__(self, option: str, text: str = "", by: str = "researcher"):
        self.option, self.text, self.by, self.cards = option, text, by, []

    def __call__(self, question, options, recommended, why, *, header="", counted=True, **_):
        self.cards.append(
            {"question": question, "options": options, "header": header, "counted": counted}
        )
        labels = {o.id: o.label for o in options}
        return Answer(
            option_id=self.option,
            label=labels.get(self.option, "other"),
            text=self.text,
            by=self.by,
        )


def _primary() -> bytes:
    frame = pd.read_csv(io.BytesIO(pair.primary_csv()))
    # the top bracket holds eight rows, listed but few: as a nominal outcome its rarest level gives
    # too few events per parameter in the rows that confirm; ordered, the cuts hold hundreds
    frame["PayBand"] = [BRACKETS[i % 25] if i > 7 else BRACKETS[25] for i in range(len(frame))]
    return frame.to_csv(index=False).encode()


def _state(tmp_path, *, proposals=None, prior=None):
    tmp_path.mkdir(parents=True, exist_ok=True)
    ctx, ws = prepared(tmp_path, primary=_primary())
    if prior is not None:
        ctx.params = {**ctx.params, PRIOR_CONFIRMATIONS_PARAM: prior}
    meanings(ws)
    call(
        ctx,
        ws,
        "map_question",
        question="How does the work setting relate to job satisfaction?",
        requirements=[
            {
                "label": "exposure",
                "kind": "exposure",
                "columns": ["RemoteWork"],
                "coverage": "exact",
            },
            {"label": "outcome", "kind": "outcome", "columns": ["PayBand"], "coverage": "exact"},
        ],
    )
    put(ws, "outcome", {"column": "PayBand", "question_id": None, "concerns": []})
    derived.refresh_split(ctx, ws)
    screen.settle(ctx, ws)
    put(
        ws, confirmations.ORDER_PROPOSALS, {"PayBand": BRACKETS} if proposals is None else proposals
    )
    return ctx, ws


def _ceiling(ws) -> str:
    return handoff.build_snapshot(ws).pair_fitness[0].claim_ceiling


@pytest.fixture
def state(tmp_path):
    return _state(tmp_path)


def test_a_proposed_order_that_decides_a_ceiling_is_asked_and_a_confirmed_order_lifts_it(state):
    ctx, ws = state
    assert _ceiling(ws) == "descriptive"  # the rarest bracket gives too few events
    ctx.ask = Researcher(confirmations.ORDER_YES)
    confirmations.settle(ctx, ws)
    (card,) = ctx.ask.cards
    assert card["header"] == confirmations.ORDER_HEADER and len(card["header"]) <= 12
    assert card["counted"] is False
    assert [o.id for o in card["options"]] == [confirmations.ORDER_YES, confirmations.ORDER_NO]
    assert "PayBand" in card["question"] and BRACKETS[0] in card["question"]
    assert "RemoteWork and PayBand" in card["question"]
    assert confirmations.confirmed_orders(ws) == {"PayBand": BRACKETS}
    assert _ceiling(ws) == "association"
    (kept,) = handoff.build_snapshot(ws).confirmations
    assert (kept.kind, kept.column, kept.earlier) == ("column_order", "PayBand", False)
    assert kept.answer == {"status": "confirmed", "labels": BRACKETS}
    assert any("column order of PayBand" in line for line in confirmations.lines(ws))


def test_a_refusal_keeps_the_labels_unordered_and_is_not_asked_again(state):
    ctx, ws = state
    ctx.ask = Researcher(confirmations.ORDER_NO)
    confirmations.settle(ctx, ws)
    confirmations.settle(ctx, ws)
    assert len(ctx.ask.cards) == 1
    assert confirmations.confirmed_orders(ws) == {}
    assert _ceiling(ws) == "descriptive"
    (kept,) = handoff.build_snapshot(ws).confirmations
    assert kept.answer == {"status": "not_ordered"}


def test_an_order_typed_in_place_of_the_proposal_is_used_when_it_names_every_label_once(state):
    ctx, ws = state
    own = list(reversed(BRACKETS))
    ctx.ask = Researcher("other", text="; ".join(own))
    confirmations.settle(ctx, ws)
    assert confirmations.confirmed_orders(ws) == {"PayBand": own}
    assert _ceiling(ws) == "association"


@pytest.mark.parametrize(
    "typed",
    ["", "low; high", "; ".join(BRACKETS[:-1]), "; ".join(BRACKETS * 2)],
    ids=["empty", "other labels", "a label left out", "labels twice"],
)
def test_a_typed_order_that_does_not_name_each_label_once_confirms_nothing(state, typed):
    ctx, ws = state
    ctx.ask = Researcher("other", text=typed)
    confirmations.settle(ctx, ws)
    assert len(ctx.ask.cards) == 1 and ctx.assumed
    assert confirmations.confirmed_orders(ws) == {} and _ceiling(ws) == "descriptive"
    assert handoff.build_snapshot(ws).confirmations == []


def test_an_answer_an_agent_gave_in_an_auto_run_confirms_nothing(state):
    ctx, ws = state
    ctx.ask = Researcher(confirmations.ORDER_YES, by="agent")
    confirmations.settle(ctx, ws)
    confirmations.settle(ctx, ws)
    assert len(ctx.ask.cards) == 1  # asked once even though nothing was confirmed
    assert confirmations.confirmed_orders(ws) == {} and _ceiling(ws) == "descriptive"


def test_a_researcher_who_is_away_is_not_asked_and_the_labels_stay_unordered(state):
    ctx, ws = state
    ctx.request.interaction_mode = InteractionMode.auto  # auto mode: the researcher is away
    ctx.ask = Researcher(confirmations.ORDER_YES)
    confirmations.settle(ctx, ws)
    assert ctx.ask.cards == [] and len(ctx.assumed) == 1
    assert confirmations.confirmed_orders(ws) == {} and _ceiling(ws) == "descriptive"


def test_an_order_that_moves_no_ceiling_is_not_asked(tmp_path):
    ctx, ws = _state(tmp_path, proposals={"RemoteWork": REMOTE})
    ctx.ask = Researcher(confirmations.ORDER_YES)
    confirmations.settle(ctx, ws)
    assert ctx.ask.cards == []  # three ordered levels or three labels: the same ceiling
    assert confirmations.orders_due(ws) == []


def test_only_the_column_whose_order_moves_a_ceiling_is_asked(tmp_path):
    ctx, ws = _state(tmp_path, proposals={"RemoteWork": REMOTE, "PayBand": BRACKETS})
    ctx.ask = Researcher(confirmations.ORDER_YES)
    confirmations.settle(ctx, ws)
    (card,) = ctx.ask.cards
    assert "PayBand" in card["question"] and "RemoteWork? " not in card["question"]
    assert set(confirmations.confirmed_orders(ws)) == {"PayBand"}


def test_a_proposal_that_does_not_list_the_levels_of_the_column_is_not_asked(tmp_path):
    ctx, ws = _state(tmp_path, proposals={"PayBand": BRACKETS[:-1]})
    ctx.ask = Researcher(confirmations.ORDER_YES)
    confirmations.settle(ctx, ws)
    assert ctx.ask.cards == [] and _ceiling(ws) == "descriptive"


def test_nothing_is_asked_before_the_screening_has_run(state):
    ctx, ws = state
    put(ws, "skipped_checks", None)
    ctx.ask = Researcher(confirmations.ORDER_YES)
    confirmations.settle(ctx, ws)
    assert ctx.ask.cards == [] and confirmations.orders_due(ws) == []


def test_a_column_nobody_proposed_an_order_for_is_not_asked(tmp_path):
    ctx, ws = _state(tmp_path, proposals={})
    ctx.ask = Researcher(confirmations.ORDER_YES)
    confirmations.settle(ctx, ws)
    assert ctx.ask.cards == [] and _ceiling(ws) == "descriptive"


def test_a_later_run_on_the_same_file_reuses_the_answer_and_a_run_on_another_file_asks(
    tmp_path, state
):
    ctx, ws = state
    ctx.ask = Researcher(confirmations.ORDER_YES)
    confirmations.settle(ctx, ws)
    prior = [c.model_dump(mode="json") for c in handoff.build_snapshot(ws).confirmations]

    later_ctx, later = _state(tmp_path / "later", prior=prior)
    later_ctx.ask = Researcher(confirmations.ORDER_NO)
    confirmations.settle(later_ctx, later)
    assert later_ctx.ask.cards == []
    assert confirmations.confirmed_orders(later) == {"PayBand": BRACKETS}
    assert [c.earlier for c in handoff.build_snapshot(later).confirmations] == [True]
    assert _ceiling(later) == "association"

    changed = [{**p, "sha256": "0" * 64} for p in prior]  # positive control: another file
    other_ctx, other = _state(tmp_path / "other", prior=changed)
    other_ctx.ask = Researcher(confirmations.ORDER_NO)
    confirmations.settle(other_ctx, other)
    assert len(other_ctx.ask.cards) == 1


def test_a_coding_the_researcher_confirmed_is_a_confirmed_order(state):
    ctx, ws = state
    coding = [{"label": b, "value": float(i), "bound": None} for i, b in enumerate(BRACKETS)]
    put(ws, "order_encodings", {"PayBand": {"labels": coding, "status": "confirmed"}})
    assert confirmations.confirmed_orders(ws) == {"PayBand": BRACKETS}
    ctx.ask = Researcher(confirmations.ORDER_NO)
    confirmations.settle(ctx, ws)
    assert ctx.ask.cards == []  # already confirmed through its coding: no second question
    assert _ceiling(ws) == "association"


def test_the_order_a_model_sends_when_it_describes_a_column_is_kept_as_a_proposal(state):
    ctx, ws = state
    card = {"variables": [dict(v) for v in ws.get("data_card")["variables"]]}
    answer = describe.BatchAnswer(
        reply={},
        items=[{"name": "RemoteWork", "measure": "ordinal", "order": REMOTE}],
        dropped={},
    )
    result = SimpleNamespace(trace=SimpleNamespace(rejections=[]), output=answer)
    log = describe.Log()
    describe.record_batch(result, card, ["RemoteWork"], log)
    assert log.orders == {"RemoteWork": REMOTE}
    merged = describe.Log()
    merged.merge(log)
    assert merged.orders == {"RemoteWork": REMOTE}
    kept = next(v for v in card["variables"] if v["name"] == "RemoteWork")
    assert kept["measure"] == "nominal"  # still only a proposal


def test_the_question_waits_for_the_screening_and_names_no_ceiling(state, monkeypatch):
    ctx, ws = state
    log = []
    monkeypatch.setattr(confirmations, "wait_for_derived", lambda names: log.append(tuple(names)))
    ctx.ask = Researcher(confirmations.ORDER_NO)
    asked = ctx.ask
    ctx.ask = lambda *args, **kwargs: (log.append("ask"), asked(*args, **kwargs))[1]
    confirmations.settle(ctx, ws)
    assert log[:2] == [(screen.DERIVED,), "ask"]
    (card,) = asked.cards
    # a ceiling is read from the screening: it must not be in words a replay compares to the letter
    assert "descriptive" not in card["question"] and "association" not in card["question"]
    assert "RemoteWork and PayBand" in card["question"]


def test_a_replay_after_the_screening_finished_puts_the_same_question(tmp_path, state):
    ctx, ws = state
    ctx.ask = Researcher(confirmations.ORDER_NO)
    confirmations.settle(ctx, ws)

    later_ctx, later = _state(tmp_path / "later")
    found = {
        "id": "floor_ceiling:RemoteWork",
        "check_id": "floor_ceiling",
        "category": "plausibility",
        "columns": ["RemoteWork"],
    }
    put(later, "findings", [found])  # the screening of the replay found more than the first one
    put(later, "skipped_checks", [{"check_id": "cluster_icc", "columns": [], "reason": "failed"}])
    later_ctx.ask = Researcher(confirmations.ORDER_NO)
    confirmations.settle(later_ctx, later)
    assert [c["question"] for c in later_ctx.ask.cards] == [c["question"] for c in ctx.ask.cards]


def _confirm_coding(ws) -> None:
    """The researcher confirms the coding of PayBand on the card of the confirmations."""
    items = [i for i in confirmations.pending(ws) if i["kind"] == "order_coding"]
    answer = Answer(option_id=confirmations.KEEP_ALL, label="", text="", by="researcher")
    confirmations._finish_card(ws, items, answer, "2026-11-13")


def _proposed_coding(ws) -> None:
    coding = [{"label": b, "value": float(i), "bound": None} for i, b in enumerate(BRACKETS)]
    entry = {"labels": coding, "status": "proposed", "rare_levels": 0}
    put(ws, "order_encodings", {"PayBand": entry})


def test_a_coding_confirmed_after_a_refusal_of_the_order_wins(state):
    ctx, ws = state
    _proposed_coding(ws)
    ctx.ask = Researcher(confirmations.ORDER_NO)
    confirmations.settle(ctx, ws)
    assert confirmations.confirmed_orders(ws) == {}
    _confirm_coding(ws)
    assert confirmations.confirmed_orders(ws) == {"PayBand": BRACKETS}
    assert _ceiling(ws) == "association"


def test_a_refusal_of_the_order_after_a_confirmed_coding_wins(state):
    ctx, ws = state
    _proposed_coding(ws)
    _confirm_coding(ws)
    assert confirmations.confirmed_orders(ws) == {"PayBand": BRACKETS}
    confirmations._record(
        ws,
        [{"kind": "column_order", "column": "PayBand", "answer": {"status": "not_ordered"}}],
        "2026-11-14",
        False,
    )
    assert confirmations.confirmed_orders(ws) == {}
    assert _ceiling(ws) == "descriptive"
