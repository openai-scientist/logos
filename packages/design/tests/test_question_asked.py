"""The plan is read against what the question stage handed on itself (``asked``, copied by code):
the rows the answer is read on, the size that matters, the side predicted, the claim, the outcome,
when it is answered and the confounders. A plan that answers another question waits for the
researcher (spec 3, part 2); one these data cannot reach goes with the conclusion as a limit."""

from __future__ import annotations

from logos_design import fill
from logos_design.critique import (
    NO_REASON,
    PROMISE,
    checklist,
    critique,
    critique_problems,
    text_hash,
)
from logos_design.model import Groups, RowFilter
from logos_design.parts import NOT_READ
from tests.fixtures import (
    bank_data,
    bank_decisions,
    bank_question,
    gpa_data,
    gpa_decisions,
    gpa_question,
)

ASKED = {
    "claim_kind": "predict",
    "level": "confirmatory",
    "confirm_on": "unseen rows",
    "outcome": "y",
    "direction": "> 0",
    "answered_when": "The gain over the baseline is estimated on the sealed rows.",
    "rivals": [],
    "confounders": [],
}


def _plan(asked=None, *, direction="increase", **changes):
    size = {"value": 0.01, "basis": "practical", "source": "The team acts on one point."}
    hypothesis = {"asked": {**ASKED, **(asked or {})}, "direction": direction,
                  "sesoi_suggestion": size}  # fmt: skip
    question = bank_question(question_type="predict", hypothesis=hypothesis)
    decisions = bank_decisions(**{"arms": [], "sesoi": 0.01, **changes})
    return fill(question, bank_data(), decisions).protocol


def _lost(protocol) -> str:
    found = [i for i in checklist(protocol) if i.id == PROMISE]
    return found[0].text if found else ""


def test_a_plan_kept_as_asked_raises_nothing():
    protocol = _plan()
    assert _lost(protocol) == ""
    states = {x.kind: x.state for x in protocol.received}
    assert states["rows"] == states["direction"] == states["claim"] == "kept"
    assert states["answered_when"] == "stated"


def test_a_confirmation_locked_as_an_exploration_waits_for_the_researcher():
    """confirmation-locked-as-exploration: asked 'unseen rows', locked 'development rows'."""
    protocol = _plan(level="exploration")
    assert "the answer was to be read on unseen rows" in _lost(protocol)

    def open_(answers):
        found = critique(
            protocol, "h", critic_items=None, answers=answers, independent=True, model="m", ran=True
        )
        return [p.code for p in critique_problems(found, required=False)]

    assert "QUESTION_CHANGED" in open_({})
    item = next(i for i in checklist(protocol) if i.id == PROMISE)
    accepted = {PROMISE: {"resolution": "limit", "reason": "The person chose to explore.",
                          "text_sha256": text_hash(item.text)}}  # fmt: skip
    assert "QUESTION_CHANGED" not in open_(accepted)


def test_the_level_asked_the_level_allowed_and_who_chose_are_kept_apart():
    """design-lowers-the-level-and-names-the-researcher (bench run 1221-223814-f358): a typed
    input asked for a confirmation, the data allow an exploration, and the platform lowered it."""
    question = bank_question(question_type="predict", external=True,
                             hypothesis={"direction": "increase"})  # fmt: skip
    few, lowered = bank_data(rows=20), bank_decisions(arms=[], level="exploration")

    def read(by):
        p = fill(question, few, lowered, level_asked="confirmation", level_by=by).protocol
        return p, next(c for c in p.choices if c.field == "level"), {x.kind: x for x in p.received}

    p, choice, asked = read("platform")
    assert (p.level_asked, p.level) == ("confirmation", "exploration")
    assert choice.set_by == "platform" and "the confirmation stays open" in choice.why
    assert (asked["rows"].asked, asked["rows"].state) == ("a confirmation", "limit")
    # the researcher agreed: the same level, recorded as theirs
    p, choice, asked = read("researcher")
    assert (p.level_asked, choice.set_by) == ("confirmation", "researcher")
    assert (asked["rows"].state, "researcher chose" in asked["rows"].plan) == ("changed", True)
    # a person who chose the confirmation did not choose the exploration it was lowered to
    p = fill(question, few, bank_decisions(arms=[])).protocol
    assert (p.level_asked, p.level) == ("confirmation", "exploration")
    assert next(c for c in p.choices if c.field == "level").set_by == "platform"


def test_a_margin_the_researcher_changes_on_purpose_is_theirs_and_the_rule_uses_it():
    for size, state in ((0.01, "kept"), (0.02, "changed")):
        p = _plan(sesoi=size)
        assert p.analysis.rule.sesoi == size and f"{size:g}" in p.analysis.rule.text
        assert next(c for c in p.choices if c.field == "sesoi").set_by == "researcher"
        (asked,) = [x for x in p.received if x.kind == "size"]
        assert (asked.asked, asked.state) == ("0.01", state)


def test_a_doubled_margin_waits_for_the_researcher():
    """margin-doubled-at-lock: 0.01 handed on, 0.02 in the locked rule."""
    assert "the size that matters was 0.01, the plan uses 0.02" in _lost(_plan(sesoi=0.02))


def test_a_flipped_or_dropped_side_waits_for_the_researcher():
    """predicted-side-flipped-at-lock: '< 0' handed on, a plan with no direction."""
    text = _lost(_plan({"direction": "< 0"}, direction="none"))
    assert "the hypothesis predicts < 0 (decrease), the plan reads none" in text
    assert "predicts" in _lost(_plan({"direction": "< 0"}, direction="increase"))
    assert "predicts" not in _lost(_plan({"direction": "< 0"}, direction="decrease"))


def test_another_claim_answered_when_or_outcome_waits_for_the_researcher():
    assert "the question is describe (descriptive)" in _lost(_plan({"claim_kind": "describe"}))
    text = _lost(_plan({"outcome": "z"}))
    assert "the question is about z, the plan measures y" in text
    question = bank_question(
        question_type="predict",
        hypothesis={"asked": ASKED, "direction": "increase", "answered_when": "Never."},
    )
    protocol = fill(question, bank_data(), bank_decisions(arms=[], sesoi=0.01)).protocol
    assert "the question is answered when" in _lost(protocol)


def test_a_confounder_left_out_of_a_comparison_of_groups_waits_for_the_researcher():
    question = bank_question(
        question_type="compare_groups",
        hypothesis={"asked": {"confounders": ["age"]}, "direction": "increase"},
    )
    found = {x.kind: x for x in fill(question, bank_data(), bank_decisions()).protocol.received}
    assert found["confounder"].asked == "age"
    assert found["confounder"].state == "changed"


def test_data_that_cannot_confirm_are_a_limit_not_a_change():
    """Asked on unseen rows, the plan asks for a confirmation, the data allow an exploration."""
    assert {x.kind: x.state for x in _plan().received}["rows"] == "kept"
    question = bank_question(question_type="predict", hypothesis={"asked": ASKED})
    few = fill(question, bank_data(rows=20), bank_decisions(arms=[], sesoi=0.01)).protocol
    assert few.level == "exploration"
    assert {x.kind: x.state for x in few.received}["rows"] == "limit"


def test_a_rival_that_is_no_set_of_columns_is_answered_by_the_design():
    """Another model or another cause: the plan tests it or says why not, item by item."""

    def items(rivals, **changes):
        question = bank_question(question_type="predict", hypothesis={"rivals": rivals})
        decisions = bank_decisions(**{"arms": [], "sesoi": 0.01, **changes})
        protocol = fill(question, bank_data(), decisions).protocol
        return {i.id: i for i in checklist(protocol) if i.id.startswith("code:rival:")}, protocol

    model = {"statement": "A support vector machine does as well", "id": "question-1",
             "check": {"kind": "model", "arm": "model:svm"}}  # fmt: skip
    cause = {"statement": "The season explains it", "id": "threat-1"}
    found, protocol = items([model, cause])
    assert found["code:rival:question-1"].verdict == "fix"
    assert "support vector machine" in found["code:rival:question-1"].text
    assert found["code:rival:threat-1"].resolution is None
    # the rival model in the matrix tells it apart; a reason given answers the cause
    why = {**cause, "why_not": "No column records the season."}
    forest = {**model, "check": {"kind": "model", "arm": "model:random_forest"}}
    found, protocol = items([forest, why])
    assert "code:rival:question-1" not in found
    assert found["code:rival:threat-1"].resolution == "limit"
    assert found["code:rival:threat-1"].reason == "No column records the season."
    rival = next(r for r in protocol.rivals if r.id == "question-1")
    assert rival.testable and "same folds" in rival.how


def _open(protocol, answers) -> list[str]:
    found = critique(
        protocol, "h", critic_items=None, answers=answers, independent=True, model="m", ran=True
    )
    return [p.code for p in critique_problems(found, required=False)]


def test_an_answer_holds_for_the_changes_it_was_given_to_only():
    """An answer accepted for one change does not settle a change made after it."""
    first = _plan(level="exploration")
    item = next(i for i in checklist(first) if i.id == PROMISE)
    answers = {PROMISE: {"resolution": "limit", "reason": "The person chose to explore.",
                         "text_sha256": text_hash(item.text)}}  # fmt: skip
    assert "QUESTION_CHANGED" not in _open(first, answers)
    later = _plan(level="exploration", sesoi=0.02)  # a second change, after the answer
    assert "QUESTION_CHANGED" in _open(later, answers)
    # an answer recorded before answers named their changes settles none
    assert "QUESTION_CHANGED" in _open(first, {PROMISE: {"resolution": "limit", "reason": "x"}})


def test_an_answer_with_no_reason_is_a_limit_that_says_so():
    first = _plan(level="exploration")
    item = next(i for i in checklist(first) if i.id == PROMISE)
    answers = {PROMISE: {"resolution": "limit", "reason": None,
                         "text_sha256": text_hash(item.text)}}  # fmt: skip
    found = critique(
        first, "h", critic_items=None, answers=answers, independent=True, model="m", ran=True
    )
    (answered,) = [i for i in found.items if i.id == PROMISE]
    assert (answered.resolution, answered.reason) == ("limit", NO_REASON)


def test_a_confirmatory_question_on_the_same_rows_planned_as_an_exploration_is_a_change():
    asked = {"confirm_on": "the same rows", "level": "confirmatory"}
    assert "the answer was to be read on the same rows" in _lost(_plan(asked, level="exploration"))
    assert {x.kind: x.state for x in _plan(asked).received}["rows"] == "kept"
    question = bank_question(question_type="predict", hypothesis={"asked": {**ASKED, **asked}})
    few = fill(question, bank_data(rows=20), bank_decisions(arms=[], sesoi=0.01)).protocol
    assert {x.kind: x.state for x in few.received}["rows"] == "limit"


def test_the_size_the_question_set_counts_even_when_the_input_suggests_another():
    """The agent filled sesoi_suggestion itself: the question's own size is still read."""
    assert "the size that matters was 0.05, the plan uses 0.01" in _lost(_plan({"sesoi": 0.05}))
    assert "size that matters" not in _lost(_plan({"sesoi": 0.01}))


def test_another_population_is_a_change_and_the_same_words_are_not():
    asked = {"population": "Card holders in 2024."}
    assert "the plan is about" not in _lost(_plan(asked, population="card holders in 2024"))
    text = _lost(_plan(asked, population="Card holders in 2019"))
    assert "the question is about Card holders in 2024., the plan is about" in text


def test_the_same_words_of_when_it_is_answered_are_no_change():
    question = bank_question(
        question_type="predict",
        hypothesis={"asked": ASKED, "direction": "increase",
                    "answered_when": "the gain over the baseline is estimated on the sealed rows"},
    )  # fmt: skip
    protocol = fill(question, bank_data(), bank_decisions(arms=[], sesoi=0.01)).protocol
    assert "answered when" not in _lost(protocol)


def test_groups_compared_the_other_way_round_flip_the_predicted_side():
    asked_groups = gpa_decisions().groups
    contrast = {"kind": "groups", "groups": asked_groups.model_dump(mode="json")}
    hypothesis = {"asked": {"direction": "< 0"}, "direction": "decrease", "contrast": contrast}
    question = gpa_question(hypothesis=hypothesis)
    same = fill(question, gpa_data(), gpa_decisions()).protocol
    assert "predicts" not in _lost(same)
    swapped = Groups(a=asked_groups.b, b=asked_groups.a, a_label="Not working",
                     b_label="Working more than 15 h")  # fmt: skip
    flipped = fill(question, gpa_data(), gpa_decisions(groups=swapped)).protocol
    assert "the plan reads decrease, with the two groups swapped" in _lost(flipped)
    other = Groups(a=[RowFilter(column="gio_lam", op=">", value=20)], b=asked_groups.b,
                   a_label="More than 20 h", b_label="Not working")  # fmt: skip
    assert "swapped" not in _lost(fill(question, gpa_data(), gpa_decisions(groups=other)).protocol)


def test_a_plan_whose_input_holds_no_copy_of_the_question_says_so():
    question = bank_question(question_type="predict", hypothesis={"direction": "increase"})
    protocol = fill(question, bank_data(), bank_decisions(arms=[], sesoi=0.01)).protocol
    found = {x.kind: x for x in protocol.received}
    assert (found["question"].state, found["question"].plan) == ("limit", NOT_READ)
    assert any(NOT_READ in limit.lower() for limit in protocol.limits)
    typed = bank_question(question_type="predict", hypothesis={"direction": "increase"},
                          external=True)  # fmt: skip
    kinds = {x.kind for x in fill(typed, bank_data(), bank_decisions(arms=[], sesoi=0.01))
             .protocol.received}  # fmt: skip
    assert "question" not in kinds


def test_a_rival_with_no_id_keeps_its_answer_when_another_rival_is_added():
    def ids(rivals):
        question = bank_question(question_type="predict", hypothesis={"rivals": rivals})
        protocol = fill(question, bank_data(), bank_decisions(arms=[], sesoi=0.01)).protocol
        return {i.text: i.id for i in checklist(protocol) if i.id.startswith("code:rival:")}

    season = {"statement": "The season drives both.", "check": {"kind": "none"}}
    before = ids([season])
    after = ids([{"statement": "Staff turnover drives both.", "check": {"kind": "none"}}, season])
    (text,) = before
    assert after[text] == before[text]


def test_without_the_plan_check_a_changed_question_raises_nothing():
    """The bench's ``no_plan_check`` ablation: the plan is not read against the question."""
    protocol = _plan(level="exploration")
    assert not [i for i in checklist(protocol, plan_check=False) if i.id == PROMISE]
    found = critique(
        protocol, "h", critic_items=None, answers={}, independent=True, model="m", ran=True,
        plan_check=False,
    )  # fmt: skip
    assert "QUESTION_CHANGED" not in [p.code for p in critique_problems(found, required=False)]
