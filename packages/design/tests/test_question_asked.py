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
from logos_design.export import document
from logos_design.model import Groups, RowFilter, Sealed
from logos_design.parts import as_asked, in_hundreds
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
    # asked with no unit, the same number is words to compare, not the same size
    for size, state in ((0.01, "stated"), (0.02, "changed")):
        p = _plan(sesoi=size)
        assert p.analysis.rule.sesoi == size and f"{size:g}" in p.analysis.rule.text
        assert next(c for c in p.choices if c.field == "sesoi").set_by == "researcher"
        (asked,) = [x for x in p.received if x.kind == "size"]
        assert (asked.asked, asked.state) == ("0.01", state)


def test_a_flipped_or_dropped_side_waits_for_the_researcher():
    """predicted-side-flipped-at-lock: '< 0' handed on, a plan with no direction."""
    text = _lost(_plan({"direction": "< 0"}, direction="none"))
    assert "the hypothesis predicts < 0 (decrease), the plan reads none" in text
    assert "predicts" in _lost(_plan({"direction": "< 0"}, direction="increase"))
    assert "predicts" not in _lost(_plan({"direction": "< 0"}, direction="decrease"))


def test_a_confounder_left_out_of_a_comparison_of_groups_waits_for_the_researcher():
    question = bank_question(
        question_type="compare_groups",
        hypothesis={"asked": {"confounders": ["age"]}, "direction": "increase"},
    )
    found = {x.kind: x for x in fill(question, bank_data(), bank_decisions()).protocol.received}
    assert found["confounder"].asked == "age"
    assert found["confounder"].state == "changed"


def _held(name="nam_hoc", hypothesis=None, **decisions):
    question = gpa_question(hypothesis={"asked": {"confounders": [name]}, **(hypothesis or {})})
    protocol = fill(question, gpa_data(), gpa_decisions(**decisions)).protocol
    return next(x for x in protocol.received if x.kind == "confounder"), protocol


def test_a_confounder_is_kept_by_what_the_main_number_holds_equal_never_by_its_name():
    """The word in the hypothesis was enough: the state went from changed to kept while the
    adjustment stayed the same."""
    by = {v.column: v for v in gpa_decisions().variables}
    found, protocol = _held()
    assert found.state == "kept" and "nam_hoc" in protocol.adjust_for
    named = {"confounders": [{"name": "nam_hoc", "measured": True, "reason": "both"}]}
    without = [v for c, v in by.items() if c != "nam_hoc"]
    for hypothesis in (None, named):
        found, protocol = _held(hypothesis=hypothesis, variables=without)
        assert "nam_hoc" not in protocol.adjust_for
        assert (found.state, "nothing says why" in found.plan) == ("changed", True)
    late = by["nam_hoc"].model_copy(update={"before": "no", "changed_by_exposure": "no"})
    found, _ = _held(variables=[*without, late])
    assert (found.state, "after the groups were set" in found.plan) == ("limit", True)
    unseen = {"confounders": [{"name": "talent", "measured": False, "reason": "both"}]}
    assert _held("talent", unseen)[0].state == "limit"


def test_a_size_is_kept_in_the_unit_the_plan_measures_and_told_in_another():
    """0.15 USD was the plan's 0.15 of grade points."""
    def read(unit, of="points", size=0.15, column="", **asked):
        question = gpa_question(hypothesis={
            "outcome": {"column": column or gpa_data().outcome, "unit": of},
            "asked": {"sesoi": 0.15, "sesoi_unit": unit, **asked}})  # fmt: skip
        made = fill(question, gpa_data(),
                    gpa_decisions(sesoi=size, primary_metric="mean_difference"))  # fmt: skip
        (x,) = [x for x in made.protocol.received if x.kind == "size"]
        return x.state, x.plan

    assert read("Points") == ("kept", "0.15") and read("mean_difference")[0] == "kept"
    assert read("USD") == ("stated", "0.15 points")
    assert read("USD", None) == ("stated", "0.15 mean_difference")
    # said to be in the unit the column holds, in other words: of that column, and no other
    recorded = {"sesoi_as_recorded": True}
    assert read("grade steps", **recorded)[0] == "kept"
    assert read("grade steps", column="weight", **recorded)[0] == "stated"
    assert read("roc_auc")[0] == read("points", size=15)[0] == "changed"


def test_three_in_a_hundred_and_three_hundredths_are_one_size():
    """Runs 1230-091316-0bd9 and 1230-094733-d5b7 asked the person to approve the arithmetic."""
    shares = "risk_difference"
    assert in_hundreds(3, "percentage points of attendance", 0.03, shares)
    assert in_hundreds(5, "more in every 100", 0.05, shares)
    assert not in_hundreds(3, "percentage points", 0.05, shares)  # another size
    assert not in_hundreds(3, "visits", 0.03, shares)
    assert not in_hundreds(3, "percent", 0.03, "mean_difference")  # a mean of percents is 3


def _read(protocol, answers, **more):
    return critique(protocol, "h", critic_items=None, answers=answers, independent=True, model="m",
                    ran=True, **more)  # fmt: skip


def _open(protocol, answers, **more) -> list[str]:
    found = _read(protocol, answers, **more)
    return [p.code for p in critique_problems(found, required=False)]


def test_an_answer_holds_for_the_changes_it_was_given_to_only():
    """An answer accepted for one change does not settle a change made after it."""
    first = _plan(level="exploration")
    assert "the answer was to be read on unseen rows" in _lost(first)
    assert "QUESTION_CHANGED" in _open(first, {})
    named = {"text_sha256": text_hash(_lost(first))}
    fixed = {PROMISE: {**named, "resolution": "fixed", "reason": "done"}}
    assert "QUESTION_CHANGED" in _open(first, fixed)  # the plan still answers another question
    answers = {PROMISE: {**named, "resolution": "limit", "reason": "The person chose to explore."}}
    assert "QUESTION_CHANGED" not in _open(first, answers)
    later = _plan(level="exploration", sesoi=0.02)  # a second change, after the answer
    assert "QUESTION_CHANGED" in _open(later, answers)
    # an answer recorded before answers named their changes settles none
    assert "QUESTION_CHANGED" in _open(first, {PROMISE: {"resolution": "limit", "reason": "x"}})
    # one with no reason says so
    bare = {PROMISE: {**named, "resolution": "limit", "reason": None}}
    (answered,) = [i for i in _read(first, bare).items if i.id == PROMISE]
    assert (answered.resolution, answered.reason) == ("limit", NO_REASON)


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
    # the same groups the other way round go back to the question's order, each with its name:
    # the rule reads the first minus the second, and the answer came out with the other sign
    turned = asked.model_copy(update={"a": asked.b, "b": asked.a, "a_label": asked.b_label,
                                      "b_label": asked.a_label})  # fmt: skip
    question = gpa_question(hypothesis={"contrast": {"groups": asked.model_dump(mode="json")}})
    assert as_asked(question, gpa_decisions(groups=turned)).groups == asked
    assert as_asked(question, gpa_decisions(groups=values)).groups == values


def _pairs_of(protocol):
    admin = {"title": "H1", "version": 1, "status": "draft", "lock_hash": None, "designer": "R",
             "approver": None, "project": "P", "history": []}  # fmt: skip
    sections = document(protocol, admin)["sections"]
    blocks = [b for s in sections for b in s["blocks"] if b["type"] == "pairs"]
    return [list(row) for b in blocks for row in b["rows"]]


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
    # the exported plan names the claim it makes, not the highest one the question allowed
    assert ["Kind of claim", "causal"] in _pairs_of(p)


def test_groups_nobody_assigned_show_a_difference_only():
    p = _effect({})
    assert p.estimand.claim == "associational"
    assert next(x for x in p.received if x.kind == "claim").state == "kept"
    assert "not what caused it" in str(brief(p))
