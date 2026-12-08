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

LABELS = ["Less than 1 year", "1", "2", "3", "More than 50 years"]
GOOD = [
    {"label": "Less than 1 year", "value": 0.5},
    {"label": "1", "value": 1},
    {"label": "2", "value": 2},
    {"label": "3", "value": 3},
    {"label": "More than 50 years", "value": 50},
]


class Asker:
    """A researcher who picks ``option`` (or an agent, with ``by``), counting the cards. Like the
    engine, it refuses a counted question past ``limit`` in one step."""

    def __init__(self, option: str, by: str = "researcher", limit: int = 3):
        self.option, self.by, self.cards, self.limit, self.spent = option, by, [], limit, 0

    def __call__(
        self, question, options, recommended, why, *, header="", counted=True, action="", **_
    ):
        if counted and self.spent >= self.limit:
            raise AskLimitReached("limit reached")
        self.spent += counted
        self.cards.append(
            {"question": question, "options": options, "header": header, "action": action}
        )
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


def test_one_by_one_confirms_nothing_and_the_card_is_not_asked_again(first):
    ctx, ws = first
    ctx.ask = Asker(confirmations.ONE_BY_ONE)
    confirmations.settle(ctx, ws)
    confirmations.settle(ctx, ws)
    assert len(ctx.ask.cards) == 1
    assert ctx.ask.cards[0]["action"] == confirmations.READINGS_ACTION
    assert not _key_confirmed(ws)
    assert orders.encodings(ws)["YearsCodePro"]["status"] == "proposed"
    assert handoff.build_snapshot(ws).confirmations == []


def test_a_reused_answer_keeps_its_run_and_is_marked_as_an_earlier_run(first, tmp_path):
    ctx, ws = first
    ctx.ask = Asker(confirmations.KEEP_ALL)
    confirmations.settle(ctx, ws)
    given = [
        {**c.model_dump(mode="json"), "from_run_id": "run-1"} for c in confirmations.snapshot(ws)
    ]
    assert {c["kind"] for c in given} >= {"key_meaning"}

    again_ctx, again = _run(tmp_path / "again", _primary(), prior=given)
    again_ctx.ask = Asker(confirmations.ONE_BY_ONE)
    confirmations.settle(again_ctx, again)

    reused = confirmations.snapshot(again)
    assert {(c.earlier, c.from_run_id) for c in reused} == {(True, "run-1")}
    key = next(r for r in dictionary_of(again) if r["column"] == "ResponseId")
    assert key["key_confirmed"] and key["source_marks"]["meaning"] == "researcher_earlier_run"


def test_an_answer_the_agent_picks_in_an_auto_run_is_followed_as_its_own_assumption(first):
    ctx, ws = first
    ctx.ask = Asker(confirmations.KEEP_ALL, by="agent")
    confirmations.settle(ctx, ws)
    confirmations.settle(ctx, ws)
    # nothing is written in the researcher's name, and a later run never reuses it as their answer
    assert not _key_confirmed(ws) and confirmations.recorded(ws)["answers"] == []
    assert handoff.build_snapshot(ws).confirmations == []
    # the stage's own state follows the assumption it published
    assert next(r for r in dictionary_of(ws) if r["column"] == "ResponseId")["key_assumed"]
    assert orders.encodings(ws)["YearsCodePro"]["status"] == orders.ASSUMED
    assert {a["kind"] for a in confirmations.recorded(ws)["assumed"]} >= {
        "key_meaning",
        "order_coding",
    }
    row = next(r for r in handoff.build_snapshot(ws).dictionary if r["column"] == "YearsCodePro")
    assert row["measure"] == "ordinal" and row["order_coding"]["status"] == orders.ASSUMED
    card = handoff.build_data_card(ws)
    variable = next(v for v in card["variables"] if v["name"] == "YearsCodePro")
    assert variable["measure"] == row["measure"]


@pytest.mark.parametrize(
    ("value", "above", "asked", "count_shown"),
    [("7", 0, True, True), ("7", 1, True, False), ("99", 0, False, False)],
    ids=["held_at_min_cell", "held_below_min_cell", "held_by_none"],
)
def test_a_named_code_held_by_few_rows_is_asked_without_its_count(
    tmp_path, value, above, asked, count_shown
):
    from logos_dataset.tools import confirm
    from logos_dataset.workspace import limits_of
    from tests.support import mapped

    (tmp_path / "count").mkdir()
    (tmp_path / "ask").mkdir()
    ctx, ws = prepared(tmp_path / "count", settings={"min_cell": 1})
    mapped(ctx, ws)
    held = confirm._rows_holding(ctx, ws, "JobSat", "7")
    assert limits_of(ws).min_cell == 1 and held > 1
    ctx, ws = prepared(tmp_path / "ask", settings={"min_cell": held + above})
    mapped(ctx, ws)
    asker = Asker(confirmations.CODE_KEEP)
    ctx.ask = asker
    found = call(ctx, ws, "confirm_codes", values=[{"column": "JobSat", "value": value}])
    texts = " ".join(card["question"] for card in asker.cards)
    # a value below the floor is still asked, its count withheld; one no row holds is refused
    # with its reason
    assert ("error" not in found) is asked and bool(asker.cards) is asked
    assert (f"{held} rows" in texts) is count_shown
    assert str(held) not in texts or count_shown
    if not asked:
        assert "no exploration row holds" in found["error"]


def test_one_value_that_cannot_be_asked_does_not_stop_the_others(tmp_path):
    from tests.support import mapped

    ctx, ws = prepared(tmp_path, settings={"min_cell": 1})
    mapped(ctx, ws)
    asker = Asker(confirmations.CODE_KEEP)
    ctx.ask = asker
    found = call(
        ctx,
        ws,
        "confirm_codes",
        values=[{"column": "JobSat", "value": "7"}, {"column": "NoSuchColumn", "value": "0"}],
    )
    assert "error" not in found and found["rejected"] == {
        "NoSuchColumn = 0": "not a column of the question"
    }
    assert found["asked"] == ["JobSat = 7"] and len(asker.cards) == 1


@pytest.mark.parametrize("exploring", [True, False], ids=["open_case", "fixed_question"])
def test_a_code_of_any_column_is_asked_only_while_the_case_is_open(tmp_path, exploring):
    from logos_dataset.workspace import put
    from tests.support import mapped

    ctx, ws = prepared(tmp_path, settings={"min_cell": 1})
    mapped(ctx, ws)
    put(ws, "question_map", [])  # an open case whose outcome awaits the researcher
    put(ws, "intent", {**(ws.get("intent") or {}), "exploring": exploring})
    asker = Asker(confirmations.CODE_KEEP)
    ctx.ask = asker
    found = call(ctx, ws, "confirm_codes", values=[{"column": "JobSat", "value": "7"}])
    assert ("error" not in found) is exploring
    assert bool(asker.cards) is exploring


@pytest.mark.parametrize("values", [["7"], ["7", "6"]], ids=["one_value", "two_values"])
@pytest.mark.parametrize(
    ("by", "kind"),
    [
        ("researcher", "explain"),
        ("agent", "explain"),
        ("away", "explain"),
        ("away", "explore_dataset"),
    ],
)
def test_a_codes_question_without_a_recommendation_defaults_to_not_known(
    tmp_path, values, by, kind
):
    from logos_dataset.workspace import code_answers
    from tests.support import mapped

    ctx, ws = prepared(tmp_path, kind=kind, settings={"min_cell": 1}, away=by == "away")
    if kind == "explain":
        mapped(ctx, ws)
    taken: list[str] = []

    def take_default(question, options, recommended, why, *, header="", action="", **_):
        # the engine opens a gate of two or three options only
        assert 2 <= len(options) <= 3
        taken.append(recommended)
        label = next(o.label for o in options if o.id == recommended)
        return Answer(option_id=recommended, label=label, text="", by=by)

    ctx.ask = take_default
    result = call(
        ctx, ws, "confirm_codes", values=[{"column": "JobSat", "value": v} for v in values]
    )
    # several values go one by one, and each card defaults to not known
    lead = [confirmations.ONE_BY_ONE] if len(values) > 1 else []
    expected = [*lead, *[confirmations.CODE_UNKNOWN] * len(values)]
    assert taken == (expected if by == "researcher" else expected[:1] if by == "agent" else [])
    assert result["put_to_researcher"] is (by == "researcher")
    assert code_answers(ws) == {} and confirmations.recorded(ws)["answers"] == []
    # nobody read the value, so the later stages analyse it both ways
    from logos_dataset.derived import sensitivity_requests

    doubts = [(r.kind, r.column, r.value) for r in sensitivity_requests(ws)]
    assert ("suspect_code", "JobSat", "7") in doubts
