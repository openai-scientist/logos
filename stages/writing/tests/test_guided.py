"""Guided runs: the researcher's own objections and their wording of reconstructed warrants are
held to the same rules as the model's."""

from logos_writing.argument import ToulminCard, questions_of
from logos_writing.paper import typed_numbers
from logos_writing.steps.debate import objections_of
from logos_writing.steps.toulmin import reworded

from .test_story import _frame


def test_an_objection_names_a_claim_argued_here_and_a_question_of_its_scheme():
    frame = _frame()
    claim = frame.statements["C1"]
    cq = questions_of(claim)[0].cq_id
    made, refused = objections_of(
        {
            "objections": [
                {"claim_id": "C1", "cq_id": cq, "text": "Other cohorts may not show this gain."},
                {"claim_id": "C1", "cq_id": "nope", "text": "A question its scheme lacks."},
                {"claim_id": "F9", "cq_id": cq, "text": "A claim nobody argued here."},
                {"claim_id": "C1", "cq_id": cq, "text": "short"},
            ]
        },
        [claim],
    )
    assert [(x.exchange_id, x.critic) for x in made] == [(f"C1.{cq}.r1", "researcher")]
    assert made[0].challenge and made[0].outcome == "undecided"
    assert len(refused) == 3
    assert "not a question of C1's scheme" in refused[0]
    assert "not a claim argued here" in refused[1]
    assert "characters" in refused[2]


def test_a_reworded_warrant_must_be_a_general_principle_without_the_studys_results():
    frame = _frame()
    frame.allowed = typed_numbers(frame.evidence)
    card = ToulminCard(claim_id="C1", claim="", data=["F1"], warrant="w", qualifier="q")
    kept, refused = reworded(
        [card],
        {
            "C1": "When a record adds to what was known at the decision point, a ranking built "
            "on it is more useful."
        },
        frame,
    )
    assert kept[0].endorsed and kept[0].warrant.startswith("When a record")
    kept, refused = reworded([card], {"C1": "Because GB-ES1 beat GB-E in H1, it is better."}, frame)
    assert not kept[0].endorsed and kept[0].warrant == "w"
    assert any("names this study's own results" in r for r in refused)
