"""The shared record types that tie a stage's prompt rules and method steps to code."""

from logos_engine.harness.rules import Boundary, MethodCard, Requirement, Rule


def test_a_requirement_without_proof_and_a_card_without_roadmap_take_empty_defaults():
    req = Requirement("state the estimand", "must", "guidance", "")
    card = MethodCard("estimand", "a published estimand guideline", "https://example.org", (req,))

    assert req.proof == ""
    assert card.roadmap == ""
    assert card.consumers == ()
    assert card.requirements[0].level == "must"


def test_a_rule_and_a_boundary_keep_their_fields_by_name():
    rule = Rule("After the lock no tool changes the plan.", "guards:locked_guard")
    bound = Boundary("hypotheses.alpha", "bound", "plan:alpha_problems")

    assert rule._fields == ("phrase", "check")
    assert bound._fields == ("field", "control", "detail")
    assert bound.control == "bound"
