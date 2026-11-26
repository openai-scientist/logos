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
