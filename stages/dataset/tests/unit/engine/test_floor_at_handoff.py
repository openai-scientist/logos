"""A question only the researcher can answer and code builds alone is put at the hand-off when the
agent never asked it, so a stage that ended early still asks it; an away researcher is asked
nothing."""

from __future__ import annotations

import pytest
from logos_engine.context import Answer

from logos_dataset import confirmations, engine, outcome_floor
from logos_dataset.workspace import put
from tests.support import mapped, prepared


def _ready(tmp_path, *, away):
    ctx, ws = prepared(tmp_path, away=away)
    mapped(ctx, ws)
    outcome = next(r["column"] for r in ws.get("question_map") if r["kind"] == "outcome")
    found = {
        "id": "zero",
        "check_id": outcome_floor.CHECK,
        "columns": [outcome, "G1"],
        "counts": {"n_rows": 600, "n_zero": 10},
    }
    put(ws, "findings", [*(ws.get("findings") or []), found])
    cards = []

    def ask(question, options, recommended, why, *, header="", **_):
        if header == confirmations.FLOOR_HEADER:
            cards.append(question)
        return Answer(option_id=outcome_floor.KEEP, label="", text="", by="researcher")

    ctx.ask = ask
    return ctx, ws, cards


@pytest.mark.parametrize(
    ("said", "asked"), [("Are these zeros real scores?", 1), ("It is 98765.", 0)]
)
def test_the_agents_own_question_goes_to_the_gate_as_written_and_a_made_up_number_does_not(
    tmp_path, said, asked
):
    from tests.support import call

    ctx, ws, cards = _ready(tmp_path, away=False)
    got = call(ctx, ws, "confirm_floor", question=said)
    # the agent's words first, then the facts as fields
    assert [c.split("\n\n")[0] for c in cards] == ([said] if asked else [])
    assert all("= 0 |" in c for c in cards)
    assert ("error" in got) == (not asked)


@pytest.mark.parametrize(("away", "cards"), [(False, 1), (True, 0)])
def test_the_zeros_of_an_outcome_are_asked_at_the_hand_off_unless_the_researcher_is_away(
    tmp_path, away, cards
):
    ctx, ws, asked = _ready(tmp_path, away=away)
    assert confirmations.floor_open(ws) != []
    engine._before_handoff(ctx, ws)
    engine._before_handoff(ctx, ws)  # asked once: the answer is stored
    assert len(asked) == cards


@pytest.mark.parametrize(("answer", "doubted"), [(None, True), (outcome_floor.KEEP, False)])
def test_the_default_of_the_zeros_question_keeps_the_doubt_and_a_keep_ends_it(
    tmp_path, answer, doubted
):
    ctx, ws, _ = _ready(tmp_path, away=False)

    def ask(question, options, recommended, why, *, header="", **_):
        # None: the researcher takes what the card offers as its default
        return Answer(option_id=answer or recommended, label="", text="", by="researcher")

    ctx.ask = ask
    engine._before_handoff(ctx, ws)
    assert (outcome_floor.doubted(ws) != []) is doubted


def _suspect(ctx, ws, *, answer, prior=None):
    """A suspect code on the outcome column and a researcher who picks ``answer`` for it."""
    from logos_contract.artifacts import PRIOR_CONFIRMATIONS_PARAM

    from logos_dataset.workspace import put_anomalies

    column = next(r["column"] for r in ws.get("question_map") if r["kind"] == "outcome")
    put_anomalies(
        ws,
        [
            {
                "id": f"code:{column}:0",
                "kind": "suspect_code",
                "columns": [column],
                "value": "0",
                "counts": {"n_rows": 12},
                "text": "t",
                "source": "code",
            }
        ],
    )
    if prior is not None:
        ctx.params = {**ctx.params, PRIOR_CONFIRMATIONS_PARAM: prior}
    cards = []

    def ask(question, options, recommended, why, *, header="", **_):
        cards.append((header, question))
        return Answer(option_id=answer, label="", text="", by="researcher")

    ctx.ask = ask
    return column, cards


@pytest.mark.parametrize(
    ("answer", "request_reason"),
    [("missing", "reads as a missing value"), ("keep", None)],
)
def test_a_suspect_code_of_the_question_is_put_to_the_researcher_in_their_name(
    tmp_path, answer, request_reason
):
    from logos_dataset import derived
    from logos_dataset.workspace import code_answers

    ctx, ws, _ = _ready(tmp_path, away=False)
    column, cards = _suspect(ctx, ws, answer=answer)
    before = derived.sensitivity_requests(ws)
    assert any(r.anomaly_id == f"code:{column}:0" for r in before)  # a doubt nobody ruled on
    engine._before_handoff(ctx, ws)
    engine._before_handoff(ctx, ws)  # asked once: the answer is stored
    assert [h for h, _ in cards if h == confirmations.CODES_HEADER] == [confirmations.CODES_HEADER]
    assert code_answers(ws) == {f"code:{column}:0": answer}
    [kept] = [c for c in confirmations.snapshot(ws) if c.kind == "suspect_code"]
    assert (kept.column, kept.answer, kept.earlier) == (column, {"values": {"0": answer}}, False)
    after = [r for r in derived.sensitivity_requests(ws) if r.anomaly_id == f"code:{column}:0"]
    # a real value is no doubt any more; a code read as missing stays a doubt that says so
    assert len(after) == (request_reason is not None)
    assert all(request_reason in r.reason for r in after)


def test_a_suspect_code_an_earlier_run_answered_on_the_same_file_is_not_asked_again(tmp_path):
    ctx, ws, _ = _ready(tmp_path, away=False)
    column, cards = _suspect(ctx, ws, answer="keep")
    sha = confirmations._sha(ws)
    given = {
        "kind": "suspect_code",
        "column": column,
        "answer": {"values": {"0": "missing"}},
        "sha256": sha,
        "at": "2026-01-01",
        "from_run_id": "run-1",
    }
    ctx.params = {**ctx.params, "prior_confirmations": [given]}
    engine._before_handoff(ctx, ws)
    assert [h for h, _ in cards if h == confirmations.CODES_HEADER] == []
    [reused] = [c for c in confirmations.snapshot(ws) if c.kind == "suspect_code"]
    assert (reused.earlier, reused.from_run_id, reused.answer) == (
        True,
        "run-1",
        {"values": {"0": "missing"}},
    )


def test_an_away_researcher_is_not_asked_about_a_suspect_code(tmp_path):
    ctx, ws, _ = _ready(tmp_path, away=True)
    _, cards = _suspect(ctx, ws, answer="missing")
    engine._before_handoff(ctx, ws)
    assert [h for h, _ in cards if h == confirmations.CODES_HEADER] == []
    assert [c for c in confirmations.snapshot(ws) if c.kind == "suspect_code"] == []
