"""The plan is read against what the question stage handed on itself (``asked``, copied by code):
the rows the answer is read on, the size that matters, the side predicted, the claim, the outcome,
when it is answered and the confounders. A plan that answers another question waits for the
researcher (spec 3, part 2); one these data cannot reach goes with the conclusion as a limit."""

from __future__ import annotations

from logos_design import fill
from logos_design.brief import brief
from logos_design.critique import (
    NO_REASON,
    PROMISE,
    checklist,
    critique,
    critique_problems,
    text_hash,
)
from logos_design.model import Groups, RowFilter, Sealed
from logos_design.parts import NOT_READ
from tests.fixtures import (
    bank_data,
    bank_decisions,
    bank_question,
    gpa_data,
    gpa_decisions,
    gpa_question,
)

#: data that can no longer confirm: their sealed rows were opened
SPENT = Sealed(method="by_time", rows=8238, spent=True)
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
    few, lowered = bank_data(sealed=SPENT), bank_decisions(arms=[], level="exploration")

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


def test_another_claim_or_outcome_waits_and_another_answered_when_is_shown():
    assert "the question is describe (descriptive)" in _lost(_plan({"claim_kind": "describe"}))
    text = _lost(_plan({"outcome": "z"}))
    assert "the question is about z, the plan measures y" in text
    question = bank_question(
        question_type="predict",
        hypothesis={"asked": ASKED, "direction": "increase", "answered_when": "Never."},
    )
    protocol = fill(question, bank_data(), bank_decisions(arms=[], sesoi=0.01)).protocol
    assert _lost(protocol) == ""
    # both texts, one under the other, on the page the person locks
    does = brief(protocol)["sections"][0]["blocks"][0]["rows"]
    said = [r for r in does if r[0].startswith("On when it is answered")]
    assert [r[1] for r in said] == [ASKED["answered_when"], "Never."]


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
    few = fill(question, bank_data(sealed=SPENT), bank_decisions(arms=[], sesoi=0.01)).protocol
    assert few.level == "exploration"
    assert {x.kind: x.state for x in few.received}["rows"] == "limit"


def test_a_rival_the_plan_cannot_tell_apart_is_listed_and_asks_for_nothing():

    def items(rivals, **changes):
        question = bank_question(question_type="predict", hypothesis={"rivals": rivals})
        decisions = bank_decisions(**{"arms": [], "sesoi": 0.01, **changes})
        protocol = fill(question, bank_data(), decisions).protocol
        return {i.id: i for i in checklist(protocol) if i.id.startswith("code:rival:")}, protocol

    model = {"statement": "A support vector machine does as well", "id": "question-1",
             "check": {"kind": "model", "arm": "model:svm"}}  # fmt: skip
    cause = {"statement": "The season explains it", "id": "threat-1"}
    found, protocol = items([model, cause])
    assert found["code:rival:question-1"].verdict == "limit"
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
    few = fill(question, bank_data(sealed=SPENT), bank_decisions(arms=[], sesoi=0.01)).protocol
    assert {x.kind: x.state for x in few.received}["rows"] == "limit"


def test_a_plan_that_confirms_what_was_asked_as_a_lead_is_a_change():
    for asked in ({"confirm_on": "new data or a replication"}, {"confirm_on": "the same rows"}):
        lost = _lost(_plan({**asked, "level": "exploratory"}))
        assert f"was to be read on {asked['confirm_on']}, the plan is a confirmation" in lost


def test_a_size_in_another_metric_than_the_plan_measures_is_a_change():
    """5 in mean absolute error is not 5 in root mean squared error."""
    p = _plan({"sesoi": 0.01, "sesoi_unit": "mae"})
    assert p.decisions.primary_metric != "mae"
    assert "the size that matters was 0.01 mae, the plan uses 0.01 " in _lost(p)
    assert "0.01 mae" not in str(brief(p)["sections"][0])
    own = _plan({"sesoi": 0.01, "sesoi_unit": p.decisions.primary_metric})
    assert "size that matters" not in _lost(own)


def test_the_size_the_question_set_counts_even_when_the_input_suggests_another():
    """The agent filled sesoi_suggestion itself: the question's own size is still read."""
    assert "the size that matters was 0.05, the plan uses 0.01" in _lost(_plan({"sesoi": 0.05}))
    assert "size that matters" not in _lost(_plan({"sesoi": 0.01}))
    said = {"sesoi": 0.05, "sesoi_unit": "share of clients", "sesoi_source": "The team's own word"}
    p = _plan(said)
    assert "the size that matters was 0.05 share of clients" in _lost(p)
    assert p.question.hypothesis["asked"]["sesoi_source"] == "The team's own word"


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


def _compared(groups=None, **asked):
    planned = gpa_decisions().groups
    contrast = {"kind": "groups", "groups": planned.model_dump(mode="json"), "text": "work, none"}
    question = gpa_question(hypothesis={"contrast": contrast, "asked": {
        "contrast": "GPA difference by work hours", "compared": ["gio_lam"], **asked}})  # fmt: skip
    protocol = fill(question, gpa_data(), gpa_decisions(groups=groups or planned)).protocol
    return next(x for x in protocol.received if x.kind == "contrast"), _lost(protocol)


def test_another_compared_column_or_other_groups_change_the_question():
    asked = gpa_decisions().groups
    same, lost = _compared()
    assert same.state == "kept" and "compares" not in lost
    column = Groups(a=[RowFilter(column="nam_hoc", op=">=", value=3)],
                    b=[RowFilter(column="nam_hoc", op="<", value=3)],
                    a_label="Later years", b_label="First years")  # fmt: skip
    found, lost = _compared(column)
    assert found.state == "changed" and "nam_hoc" in found.plan and "gio_lam" in found.asked
    assert "compares" in lost
    values = asked.model_copy(update={"a": [RowFilter(column="gio_lam", op=">", value=20)]})
    found, lost = _compared(values)
    assert found.state == "changed" and "gio_lam > 20" in found.plan and "compares" in lost
    # the input itself may name another column than the question asked about
    found, _ = _compared(compared=["nganh"])
    assert found.state == "changed" and "nganh" in found.asked
    # the same rows written in another way are the same groups
    for a, b in ((asked.a, [RowFilter(column="gio_lam", op="in", value=[0])]),
                 ([RowFilter(column="gio_lam", op=">", value=15.0)], asked.b)):  # fmt: skip
        assert _compared(asked.model_copy(update={"a": a, "b": b}))[0].state == "kept"
    # the same groups the other way round are told by the side they predict
    turned = asked.model_copy(update={"a": asked.b, "b": asked.a})
    assert _compared(turned)[0].state == "kept"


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


ADULTS = {"column": "nam_hoc", "op": ">=", "value": 2}


def _of(eligibility, **changes):
    hypothesis = {"population": {"text": "Later years only.", "eligibility": eligibility}}
    question = gpa_question(hypothesis=hypothesis)
    return fill(question, gpa_data(), gpa_decisions(population="Later years only.", **changes))


def test_a_condition_on_the_rows_the_plan_does_not_apply_is_said_on_the_plan():
    made = _of([ADULTS])
    p = made.protocol
    assert any("nam_hoc >= 2" in x and "does not apply" in x for x in p.limits)
    assert any("unless the data hold only those rows" in x for x in p.limits)
    assert "does not apply nam_hoc >= 2" in p.estimand.population
    (row,) = [r for r in p.received if r.kind == "population" and r.state == "limit"]
    assert row.asked == "nam_hoc >= 2"
    (problem,) = [x for x in made.problems if x.code == "POPULATION_NOT_APPLIED"]
    assert not problem.blocking


def test_a_condition_both_groups_hold_is_applied_and_is_no_other_question():
    """The plan advised to add it to both groups, then said the question had changed and that the
    groups drawn at random showed no cause."""
    groups = gpa_decisions().groups
    both = groups.model_copy(
        update={s: [RowFilter(**ADULTS), *getattr(groups, s)] for s in ("a", "b")}
    )
    asked = {"contrast": "work hours", "compared": ["gio_lam"], "claim_kind": "effect",
             "assigned": {"gio_lam": "drawn by lot"}}  # fmt: skip

    def made(eligibility):
        return fill(gpa_question(hypothesis={
            "population": {"text": "Later years only.", "eligibility": eligibility},
            "contrast": {"kind": "groups", "groups": groups.model_dump(mode="json")},
            "asked": asked,
        }), gpa_data(), gpa_decisions(population="Later years only.", groups=both))  # fmt: skip

    # the same condition, written as another input writes a number
    applied = made([{**ADULTS, "value": 2.0}])
    assert not any("does not apply" in x for x in applied.protocol.limits)
    assert not any(x.code == "POPULATION_NOT_APPLIED" for x in applied.problems)
    assert "compares" not in _lost(applied.protocol)
    assert applied.protocol.estimand.claim == "causal"
    # a condition the question never asked for is another question, in both groups too
    added = made([]).protocol
    assert "nam_hoc" in _lost(added) and added.estimand.claim == "associational"


def _effect(assigned, **decisions):
    asked = {"claim_kind": "effect", **({"assigned": assigned} if assigned else {})}
    question = gpa_question(hypothesis={"asked": asked, "claim": "associational"})
    return fill(question, gpa_data(), gpa_decisions(**decisions)).protocol


def test_groups_assigned_at_random_keep_the_causal_claim():
    """An effect question whose data source quotes a random draw came out as "a difference, not
    what caused it"."""
    p = _effect({"gio_lam": "hours were drawn at random for each student"})
    assert p.estimand.claim == "causal" and p.e_value is None
    (claim,) = [x for x in p.received if x.kind == "claim"]
    assert claim.state == "kept" and "causal" in claim.asked and "causal" in claim.plan
    said = str(brief(p))
    assert "as drawn at random: “hours were drawn at random for each student”" in said
    assert "not what caused it" not in said


def test_groups_nobody_assigned_show_a_difference_only():
    p = _effect({})
    assert p.estimand.claim == "associational"
    assert next(x for x in p.received if x.kind == "claim").state == "kept"
    assert "not what caused it" in str(brief(p))


def test_groups_of_another_column_than_the_assigned_one_claim_less_and_say_so():
    p = _effect({"hoc_bong": "drawn at random"})
    assert p.estimand.claim == "associational"
    assert next(x for x in p.received if x.kind == "claim").state == "limit"
