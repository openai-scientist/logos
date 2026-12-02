"""A finding of a hypothesis is a result of the record: the debate may limit how far it holds,
but only the record itself can show it wrong. RUN-0932 (v137) dropped both confirmatory findings
because two objections about how far they hold were upheld instead of conceded."""

from __future__ import annotations

from types import SimpleNamespace

from logos_writing.prompts import JUDGE
from logos_writing.steps.debate import Ruling, upheld_on_result_problems

FRAME = SimpleNamespace(
    statements={
        "F1": SimpleNamespace(statement_id="F1", type="finding", hypothesis_id="H1"),
        "C1": SimpleNamespace(statement_id="C1", type="conclusion", hypothesis_id=None),
    },
    ledger={"H1-main": 1},
    evidence=SimpleNamespace(
        pkg=SimpleNamespace(results=SimpleNamespace(checks=[SimpleNamespace(check_id="H1-leak")]))
    ),
)


def _r(*grounds):
    return Ruling(exchange_id="x1", outcome="upheld", reason="r", grounds=list(grounds))


def test_a_challenge_to_how_far_a_result_holds_is_conceded_not_upheld():
    on_f1 = SimpleNamespace(claim_id="F1")
    (told,) = upheld_on_result_problems(_r(), on_f1, FRAME)
    assert "conceded with the qualifier it needs" in told
    # the record itself showing the result wrong may uphold it
    assert upheld_on_result_problems(_r("H1-leak"), on_f1, FRAME) == []
    assert upheld_on_result_problems(_r("H1-main"), on_f1, FRAME) == []
    # a conclusion is a reading, which a challenge may defeat
    assert upheld_on_result_problems(_r(), SimpleNamespace(claim_id="C1"), FRAME) == []
    assert "a result of the record, not a reading of it" in " ".join(JUDGE.split())
