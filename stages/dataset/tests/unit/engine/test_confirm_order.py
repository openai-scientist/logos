"""The researcher is asked once to confirm the order of a column's labels when the order decides a
pair's claim ceiling. A confirmed order reads the column as ordinal levels; no answer, a refusal or
an unusable answer leaves the labels unordered and the ceiling where it was."""

from __future__ import annotations

import io

import pandas as pd
import pytest
from logos_contract.artifacts import PRIOR_CONFIRMATIONS_PARAM
from logos_contract.runs import InteractionMode
from logos_engine.context import Answer

from logos_dataset import confirmations, derived, handoff, screen
from logos_dataset.workspace import dictionary_of, put
from tests.support import call, meanings, pair, prepared

#: Twenty-six ordered pay brackets, as the labels of one survey question.
BRACKETS = [f"${i * 1000}-{i * 1000 + 999}" for i in range(26)]
REMOTE = ["Remote", "Hybrid", "In-person"]


class Researcher:
    """A researcher who picks ``option`` (with ``text`` when it is ``other``), or an agent."""

    def __init__(self, option: str, text: str = "", by: str = "researcher"):
        self.option, self.text, self.by, self.cards = option, text, by, []

    def __call__(
        self, question, options, recommended, why, *, header="", counted=True, action="", **_
    ):
        self.cards.append(
            {
                "question": question,
                "options": options,
                "header": header,
                "counted": counted,
                "action": action,
            }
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
    # the key is confirmed, so the card of readings has nothing to put and only the order is asked
    put(
        ws,
        "dictionary",
        [{**r, "key_confirmed": True} if r["role"] == "key" else r for r in dictionary_of(ws)],
    )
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
    assert card["action"] == confirmations.ORDER_ACTION
    assert [o.id for o in card["options"]] == [confirmations.ORDER_YES, confirmations.ORDER_NO]
    assert "PayBand" in card["question"] and BRACKETS[0] in card["question"]
    assert "RemoteWork and PayBand" in card["question"]
    assert confirmations.confirmed_orders(ws) == {"PayBand": BRACKETS}
    assert _ceiling(ws) == "association"
    (kept,) = handoff.build_snapshot(ws).confirmations
    assert (kept.kind, kept.column, kept.earlier) == ("column_order", "PayBand", False)
    assert kept.answer == {"status": "confirmed", "labels": BRACKETS}
    assert any("column order of PayBand" in line for line in confirmations.lines(ws))


def test_an_order_an_agent_assumed_in_an_auto_run_stands_as_its_own_not_the_researchers(state):
    ctx, ws = state
    ctx.ask = Researcher(confirmations.ORDER_YES, by="agent")
    confirmations.settle(ctx, ws)
    confirmations.settle(ctx, ws)
    assert len(ctx.ask.cards) == 1  # asked once
    assert confirmations.confirmed_orders(ws) == {"PayBand": BRACKETS}
    assert _ceiling(ws) == "association"
    # no answer of the researcher is recorded; the order is kept apart as the run's assumption
    snapshot = handoff.build_snapshot(ws)
    assert snapshot.confirmations == []
    assert next(r["measure"] for r in snapshot.dictionary if r["column"] == "PayBand") == "ordinal"
    (assumed,) = confirmations.recorded(ws)["assumed"]
    assert (assumed["kind"], assumed["column"]) == ("column_order", "PayBand")


def test_a_researcher_who_is_away_is_not_asked_and_the_labels_stay_unordered(state):
    ctx, ws = state
    ctx.request.interaction_mode = InteractionMode.auto  # auto mode: the researcher is away
    ctx.ask = Researcher(confirmations.ORDER_YES)
    confirmations.settle(ctx, ws)
    assert ctx.ask.cards == [] and len(ctx.assumed) == 1
    assert confirmations.confirmed_orders(ws) == {} and _ceiling(ws) == "descriptive"


def test_a_proposed_order_with_no_labels_is_never_put_to_the_researcher(tmp_path):
    # A model that read a coded column as ordered but listed no labels (a live run asked "lowest
    # first: ." with "Yes, in this order" recommended) proposes no order: nothing is asked.
    ctx, ws = _state(tmp_path, proposals={"PayBand": []})
    ctx.ask = Researcher(confirmations.ORDER_YES)
    confirmations.settle(ctx, ws)
    assert ctx.ask.cards == []
    assert confirmations.confirmed_orders(ws) == {} and _ceiling(ws) == "descriptive"
