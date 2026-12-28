"""Step 5 written out before any result: how each result will be read, the figures the report will
show, and how hypotheses handed on together are read as one family."""

from __future__ import annotations

import copy
from typing import Any

from fixtures import bank_data, bank_decisions, bank_question, gpa_data
from test_inputs import AGG, gpa_input

from logos_design import fill
from logos_design.check import content_hash, plan_hash
from logos_design.export import document
from logos_design.inputs import DesignInput, prefilled, question_of, tightened


def _two(second: dict[str, Any] | None = None) -> dict[str, Any]:
    doc = gpa_input()
    h2 = copy.deepcopy(doc["hypotheses"][0])
    h2.update(
        {
            "id": "H2",
            "statement": "Students working more than 15 hours a week fail more courses.",
            "prediction": "Working students fail more courses.",
        }
    )
    h2.update(second or {})
    doc["hypotheses"].append(h2)
    return doc


def _filled(doc: dict[str, Any], hid: str = "H1", **kw: Any):
    parsed = DesignInput.model_validate(doc)
    question = question_of(parsed, hid)
    data = tightened(gpa_data(), parsed)
    decisions, _ = prefilled(parsed, hid, ["mean_difference"])
    level = kw.pop("level", "confirmation")
    decisions = decisions.model_copy(update={"sesoi": 0.15, "level": level})
    return fill(question, data, decisions, aggregates=AGG, **kw)


def test_each_result_of_the_rule_has_its_reading_and_the_predicted_side_fits():
    p = _filled(gpa_input()).protocol
    by = {r.id: r for r in p.readings}
    # "decrease": the working group is predicted lower on a measure where higher reads better
    assert by["worse"].hypothesis == "fits_side"
    assert by["better_meaningful"].hypothesis == "against"
    assert by["equivalent"].hypothesis == "against"
    assert by["inconclusive"].hypothesis == "not_settled"
    assert "0.15" in by["better_meaningful"].when
    assert "Working more than 15 h" in by["worse"].say
    # of groups a side is higher or lower: more deaths are not "better" (bench 1222-181941-93d6)
    assert "is lower than" in by["worse"].say and by["worse"].conclusion == "Lower"
    said = " ".join([p.analysis.rule.text, *(r.say + r.conclusion + r.when for r in by.values())])
    assert "better" not in said.lower() and "worse" not in said.lower()
    # what qualifies every reading: the refutation the hypothesis stage named, the rivals left open
    assert "±0.15" in by["falsified"].say
    assert by["rivals_open"].hypothesis == "qualifies"


def test_a_model_predicted_to_score_lower_is_not_read_as_predicted_better():
    """predicted-side-flipped-at-lock: "AP model minus baseline" predicted below 0."""

    def fits(direction, metric="average_precision"):
        question = bank_question(question_type="predict", hypothesis={"direction": direction})
        decisions = bank_decisions(arms=[], primary_metric=metric)
        return {r.id: r.hypothesis for r in fill(question, bank_data(), decisions)
                .protocol.readings}  # fmt: skip

    lower, higher = fits("decrease"), fits("increase")
    assert (lower["worse"], lower["better_meaningful"]) == ("fits_side", "against")
    assert (higher["worse"], higher["better_meaningful"]) == ("against", "fits")
    # where less is better, a lower score is the better side
    assert fits("decrease", "brier")["better_meaningful"] == "fits"


def test_an_exploration_reads_every_result_as_a_lead():
    p = _filled(gpa_input(), level="exploration").protocol
    assert any(r.id == "exploration" for r in p.readings)
    assert p.readings[0].say.startswith("As a lead only")


def test_a_hypothesis_of_no_difference_is_supported_only_by_equivalence():
    p = _filled(gpa_input(direction="no_difference")).protocol
    by = {r.id: r.hypothesis for r in p.readings}
    assert by["equivalent"] == "fits" and by["better_meaningful"] == "against"
    # as far on the other side goes against it too; short of that size it settles nothing
    assert by["worse_meaningful"] == "against" and by["worse"] == "not_settled"


def test_a_difference_predicted_short_of_the_size_that_matters_is_read_on_that_size():
    by = {r.id: r for r in _filled(gpa_input(direction="below_size")).protocol.readings}
    assert by["one_side_fits"].hypothesis == "fits" and "below 0.15" in by["one_side_fits"].when
    assert by["equivalent"].hypothesis == by["worse"].hypothesis == "fits"
    assert by["better_meaningful"].hypothesis == "against"


def test_the_figures_follow_the_question_and_the_checks_kept():
    p = _filled(gpa_input()).protocol
    # the GPA plan adjusts for income and major: the balance of the two groups is shown
    assert [f.key for f in p.figures] == ["flow", "balance", "effect", "groups", "robustness"]
    assert [f.id for f in p.figures] == ["F1", "F2", "F3", "F4", "F5"]


def test_a_single_hypothesis_has_no_family():
    p = _filled(gpa_input()).protocol
    assert p.question.family is None and p.family is None


def test_two_primary_hypotheses_share_the_level_by_holm_at_confirmation():
    p = _filled(_two()).protocol
    admin = {"title": "H1", "version": 1, "status": "draft", "lock_hash": None, "history": []}
    assert "family" in {section["id"] for section in document(p, admin)["sections"]}
    assert p.family is not None and p.family.primary == 2
    assert p.family.combine == "holm" and p.family.combine_set_by == "standard"
    assert p.family.alpha == 0.025
    # the rule says the family sets its level (live run v5: it read "95%" under Holm)
    # the rule says how Execution judges its tests in the family (live run v5)
    assert p.analysis.rule.family and "Holm-adjusted p-value with 0.05" in p.analysis.rule.family
    assert "held to 0.025" in p.analysis.rule.family
    assert p.diagnosis is not None and p.diagnosis.alpha == 0.025
    assert any(r.id == "family_holm" for r in p.readings)
    # the same document gives the same family to each of its designs
    other = _filled(_two(), hid="H2").protocol
    assert other.family is not None and other.family.key == p.family.key


def test_at_exploration_the_family_says_holm_shares_no_level():
    p = _filled(_two(), level="exploration").protocol
    assert p.family is not None and p.family.alpha == 0.05
    assert "no level is shared out" in p.family.text
    assert p.analysis.rule.family and "judged at 0.05" in p.analysis.rule.family


def test_a_secondary_hypothesis_does_not_count_in_the_family():
    p = _filled(_two({"primary": False})).protocol
    assert p.family is not None and p.family.primary == 1 and p.family.alpha == 0.05
    # never counted, so its own plan explores: a confirmation would be one nobody corrected for
    other = _filled(_two({"primary": False}), hid="H2").protocol
    assert (p.ceiling.level, other.ceiling.level) == ("confirmation", "exploration")
    assert other.level == "exploration" and other.validation.sealed is not True


def test_every_hypothesis_needed_tests_each_at_the_full_level():
    p = _filled(_two(), family_combine="all").protocol
    assert p.family is not None and p.family.alpha == 0.05
    assert p.family.combine_set_by == "researcher"


def test_how_the_family_combines_does_not_change_what_the_dry_run_ran():
    a = _filled(_two()).protocol
    b = _filled(_two(), family_combine="all").protocol
    assert plan_hash(a, "x") == plan_hash(b, "x")
    # but a reader reads it: a fix there is a change of the plan for the critic (live run v5)
    assert content_hash(a) != content_hash(b)


def test_a_hypothesis_of_a_family_says_so_in_its_analysis():
    """The critic's finding on a live run: the analysis said no correction was needed while the
    hypothesis was read with another primary one."""
    assert _filled(_two()).protocol.analysis.multiplicity == "family"
    assert _filled(gpa_input()).protocol.analysis.multiplicity == "none_needed"


def test_the_readings_of_a_comparison_never_overlap():
    """An interval within ±margin that excludes zero is 'equivalent' only (rules.apply reads it
    first): the 'better, size unclear' reading says it is not wholly within the margin."""
    by = {r.id: r.when for r in _filled(gpa_input()).protocol.readings}
    assert "not wholly within ±0.15" in by["better_size_unclear"]


def test_a_reason_or_a_margin_keeps_the_dry_run_and_a_model_does_not():
    base = _filled(_two()).protocol
    reason = base.model_copy(
        update={
            "decisions": base.decisions.model_copy(
                update={
                    "sesoi": (base.decisions.sesoi or 0.01) * 2,
                    "sesoi_source": "another paper",
                }
            )
        }
    )
    assert plan_hash(base, "x") == plan_hash(reason, "x")
    assert plan_hash(base, "x") != plan_hash(base, "y")  # the run function changed
    split = base.model_copy(
        update={"validation": base.validation.model_copy(update={"group_by": ["nganh"]})}
    )  # what the sandbox splits by changed
    assert plan_hash(base, "x") != plan_hash(split, "x")


def test_a_description_with_no_precision_asked_claims_nothing_better():
    from logos_design import fill
    from logos_design.rules import apply
    from tests.fixtures import bank_data, bank_decisions, bank_question

    p = fill(
        bank_question(question_type="describe"),
        bank_data(),
        bank_decisions(primary_metric="proportion", arms=[], sesoi=None),
    ).protocol
    assert "better" not in p.analysis.rule.text and "interval" in p.analysis.rule.text
    assert apply(p.analysis.rule, 0.28, 0.40) == "estimated"
    assert "estimated" in [r.id for r in p.readings]


def test_the_precision_of_a_plan_is_the_one_its_own_method_was_rehearsed_at():
    from logos_design import fill
    from logos_design.brief import brief
    from logos_design.fill import Aggregates
    from logos_design.model import DryRun
    from tests.fixtures import gpa_data, gpa_decisions, gpa_question

    given = (gpa_question(), gpa_data(), gpa_decisions())
    counts = Aggregates(n_a=400, n_b=400, sd=0.5)
    assert fill(*given, aggregates=counts).protocol.precision.half_width < 0.15
    missed = {"draws": 200, "missed": 0.2, "half_width": 0.17}
    dry = DryRun(plan_hash="p", run_function_sha256="r", status="passed", rows=800,
                 calibration={"platform": {"no_difference": missed, "rows": 800}})  # fmt: skip
    made = fill(*given, aggregates=counts, dry=dry)
    p, power = made.protocol, made.protocol.diagnosis.power_at_sesoi
    assert p.precision.half_width == 0.17 and power < 0.5
    # the numbers are told, whatever they are, and no verdict stands on them
    assert not [x for x in made.problems if x.field in ("precision", "diagnosis")]
    assert any(r.id == "power_at_size" and f"{power:.0%}" in r.say for r in p.readings)
    (weak, more) = [s for s in brief(p)["sections"] if s["id"].startswith("unsure")]
    told = " ".join([*weak["blocks"][0]["items"], *more["blocks"][0]["items"]])
    assert f"about {power:.0%}" in told and "about 0.17 to each side" in told
    assert "20% of its rehearsals" in p.limits[-1]
