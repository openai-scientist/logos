"""What a blind reader found the report left out: too few independent units to confirm on, a gain
the scale has no room for, and a locked analysis that disagrees with the main one."""

from __future__ import annotations

import pytest
from test_family_run import _protocols

from logos_execution.evidence import bootstrap, fewest_units, registered
from logos_execution.family import (
    Member,
    after_reading,
    before_seal,
    no_room,
    read_family,
    with_forks,
)
from logos_execution.forks import ForkReading, variants
from logos_execution.label import Deviation, label
from logos_execution.report import render
from logos_execution.results import Arm, Item, Result


def _result(units: int, reference: float) -> Result:
    draws = [0.001 * (i % 5 - 2) for i in range(200)]
    item = Item(
        key="C2-C1", kind="comparison", metric="average_precision", compared="C2",
        reference="C1", label="forest minus line", evidence=bootstrap(0.0, draws, units),
    )  # fmt: skip
    arm = Arm(config="C1", name="line", metric="average_precision", value=reference, folds=1)
    return Result(
        design="D-H1", member="H1", part="sealed", question_type="predict", items=[item],
        arms=[arm], not_computed=[], rows=1000, environment=None, hashes={},
    )  # fmt: skip


def _read(units: int, reference: float = 0.5):
    p = _protocols()["D-H1"]
    result = _result(units, reference)
    return (
        p,
        result,
        read_family([Member(design="D-H1", protocol=p, result=result, label=label(p, "sealed"))]),
    )


def test_the_fewest_units_are_those_whose_full_agreement_is_rare():
    assert fewest_units(0.05) == 6 and 2 / 2**6 <= 0.05 < 2 / 2**5
    assert fewest_units(0.01) == 8


@pytest.mark.parametrize(("units", "level"), [(4, "exploration"), (5, "exploration"),
                                              (6, "confirmation")])  # fmt: skip
def test_too_few_independent_units_never_confirm(units, level):
    _, _, (one,) = _read(units)
    assert one.level == level and one.units == units
    # no power is read from a spread that so few units cannot tell
    assert (one.sensitivity is None) == (level == "exploration")
    assert ("independent units" in " ".join(one.reasons)) == (level == "exploration")


@pytest.mark.parametrize(("share", "kind"), [(0.0, "same"), (0.1, "agent")])
def test_an_analysis_that_would_repeat_the_main_one_is_left_to_nobody(share, kind):
    from logos_design.model import Fork, MissingPlan, MissingRow

    p = _protocols()["D-H1"]
    forks = [Fork(id=i, name=i, change="x", why="x", source="standard")
             for i in ("robust_standard_errors", "missing_handling_alternatives")]  # fmt: skip
    missing = MissingPlan(rows=[MissingRow(column="x", use="predictor", share=share)],
                          primary="none", primary_text="x")  # fmt: skip
    rolling = p.validation.model_copy(update={"scheme": "rolling_origin"})
    p = p.model_copy(update={"validation": rolling})
    forks.append(Fork(id="bayesian_correlated_t", name="b", change="x", why="x", source="standard"))
    robust, other, bayes = variants(p.model_copy(update={"forks": forks, "missing": missing}))
    assert robust.kind == "same" and robust.why
    assert other.kind == kind
    assert bayes.kind == "computed"


def test_a_gain_the_scale_has_no_room_for_is_said_before_and_after_the_seal():
    p, result, (one,) = _read(100, reference=0.995)  # the margin is 0.01
    assert "No room for a gain" in one.notes[0]
    assert no_room(p, _result(100, 0.98)) == {}
    asked = p.model_copy(update={"question_type": "compare_methods"})
    assert len(before_seal(asked, result, 4)) == 2 and before_seal(p, result, 4) == []


def test_a_locked_analysis_that_disagrees_makes_the_result_fragile_wherever_it_is_said():
    p, _, readings = _read(100)
    other = readings[0].decision.model_copy(
        update={"conclusion": "inconclusive", "text": "Inconclusive"}
    )
    fork = ForkReading(
        design="D-H1", member="H1", part="sealed", fork="unseen_seeds_recheck",
        name="unseen seeds", kind="run", key="C2-C1", decision=other, main="equivalent",
        holds=False,
    )  # fmt: skip
    (one,) = with_forks(readings, [fork])
    assert one.fragile == ["unseen seeds: Inconclusive"]
    text = render(
        held={"title": "T"}, products=[], protocols={"D-H1": p}, readings=[one], deviations=[],
        conclusions={}, not_computed=[], forks=[fork],
    )  # fmt: skip
    results, ours = text.split("## 3. Results")[1], text.split("## 6. ")[1]
    assert "fragile" in results.split("## 4.")[0] and "fragile" in ours


def _group_item(a: int, b: int) -> Item:
    return Item(
        key="E1", kind="estimate", metric="mean_difference", label="a minus b",
        evidence=registered(0.4, 0.3, 0.5, a + b, df=a + b - 2), method="m",
        units={"units": a + b, "units_a": a, "units_b": b},
    )  # fmt: skip


@pytest.mark.parametrize(("a", "b", "level"), [(3, 3, "exploration"), (4, 4, "confirmation"),
                                               (2, 30, "confirmation")])  # fmt: skip
def test_groups_of_too_few_units_never_confirm(a, b, level):
    p = _protocols()["D-H1"]
    result = _result(100, 0.5).model_copy(update={"items": [_group_item(a, b)], "arms": []})
    (one,) = read_family(
        [Member(design="D-H1", protocol=p, result=result, label=label(p, "sealed"))]
    )
    assert one.level == level and one.units == a + b
    assert "interval is computed over them" in one.notes[0]


def test_rows_with_no_unit_column_are_read_by_the_rule_of_the_units():
    from logos_execution.family import few_for
    from logos_execution.results import read

    p = _protocols()["D-H1"]
    p = p.model_copy(update={
        "question_type": "compare_groups",
        "analysis": p.analysis.model_copy(update={"test": "registered_method_ci"}),
    })  # fmt: skip

    def few(a, b):
        result = read(p, design="d", member="H1", part="sealed",
                      facts={"estimate": {"method": "m", "n_a": a, "n_b": b, "df": a + b - 2}},
                      scores={"estimate": {"values": [0.4, 0.3, 0.5], "finite": True}})  # fmt: skip
        return few_for(result.items[0], 0.05)

    assert "3 and 3 independent units" in few(3, 3) and few(2, 7) and few(4, 4) is None


def test_a_few_origins_are_each_shown_and_nothing_is_concluded_from_their_range():
    """0.02, 0.03 and 0.05 are all above a margin of 0.01: read as an interval that was a yes."""
    from logos_execution.evidence import spread

    p = _protocols()["D-H1"]
    result = _result(100, 0.5)
    item = result.items[0].model_copy(update={"evidence": spread([0.02, 0.03, 0.05])})
    result = result.model_copy(update={"part": "development", "items": [item], "arms": []})
    (one,) = read_family(
        [Member(design="D-H1", protocol=p, result=result, label=label(p, "development"))]
    )
    assert one.decision is None and "in order: 0.02; 0.03; 0.05; too few" in one.why_no_conclusion


def test_a_test_changed_after_a_result_lowers_the_claim_and_keeps_the_numbers():
    _, _, readings = _read(100)
    assert readings[0].level == "confirmation"
    late = Deviation(design="D-H1", what="w", why="w", after_results=True, changes_test=True,
                     by="p", at="now")  # fmt: skip
    (one,) = after_reading(readings, [late])
    assert one.level == "exploration" and one.decision == readings[0].decision
    assert "after a result was seen" in one.reasons[0]
    for other in ({"design": "other"}, {"after_results": False}, {"changes_test": False}):
        assert after_reading(readings, [late.model_copy(update=other)]) == readings


def test_a_hypothesis_too_small_to_confirm_does_not_make_the_other_easier_to():
    """z = 2.2 on both: by Holm 0.06, neither is settled. H2 rests on 4 units: taken out of the
    family before it was read, it left H1 alone at 0.03, a difference nobody found."""
    members = [
        Member(design=d, protocol=p, label=label(p, "sealed"), result=_result(100, 0.5).model_copy(
            update={"design": d, "member": d[2:], "arms": [], "items": [Item(
                key="E1", kind="estimate", metric="m", label="a minus b", units={"units": units},
                evidence=registered(0.022, 0.0024, 0.0416, 100))]}))
        for (d, p), units in zip(_protocols().items(), (100, 4), strict=True)
    ]  # fmt: skip
    one, two = read_family(members)
    assert (one.level, two.level) == ("confirmation", "exploration")
    assert one.decision.conclusion == "inconclusive"


@pytest.mark.parametrize("lost", ["never run", "code check failed"])
def test_a_hypothesis_with_no_usable_result_still_counts_in_its_family(lost):
    """p = 0.028 on H1: with H2 of the locked family gone it was confirmed at 0.028, not 0.056."""
    members = [
        Member(design=d, protocol=p, label=label(p, "sealed", code_check=check),
               result=_result(100, 0.5).model_copy(update={
                   "design": d, "member": d[2:], "arms": [], "items": [Item(
                       key="E1", kind="estimate", metric="m", label="a minus b",
                       evidence=registered(0.022, 0.0024, 0.0416, 100))]}))
        for (d, p), check in zip(_protocols().items(), ("passed", "mismatch"), strict=True)
    ]  # fmt: skip
    one = read_family(members[:1] if lost == "never run" else members)[0]
    assert one.level == "confirmation" and one.decision.conclusion == "inconclusive"
    assert one.decision.p_adjusted["better"] == pytest.approx(2 * one.decision.p["better"])
    assert one.decision.read_with == ["H2" if lost == "never run" else "D-H2/sealed/E1"]


def test_a_data_limit_on_predictors_is_run_by_code_without_them():
    from logos_design.model import DataLimit, Fork

    from logos_execution.forks import plan_of

    p = _protocols()["D-H1"]
    kept, dropped = p.features[0], p.features[1]
    data = p.data.model_copy(update={"limitations": [
        DataLimit(id="L1", kind="finding", text="codes unknown", columns=[dropped]),
    ]})  # fmt: skip
    fork = Fork(id="limit:L1", name="Without the limit L1", change="Repeat it without a.", why="x",
                source="limitation")  # fmt: skip
    (variant,) = variants(p.model_copy(update={"forks": [fork], "data": data}))
    assert variant.kind == "run" and variant.drop == (dropped,)
    assert variant.name == "Repeat it without a"  # a plan locked before named it by the limit's id
    plan = {"features": list(p.features), "configs": [{"id": "C1", "columns": [kept, dropped]}]}
    ran = plan_of(p, variant, plan)
    assert dropped not in ran["features"] and kept in ran["features"]
    assert ran["configs"][0]["columns"] == [kept]


@pytest.mark.parametrize("part", ["development", "sealed"])
def test_the_interval_is_said_by_the_methods_of_the_rows_that_ran(part):
    p, _, (one,) = _read(8)
    one = one.model_copy(update={"part": part})
    text = render(
        held={"title": "T"}, products=[], protocols={"D-H1": p}, readings=[one], deviations=[],
        conclusions={}, not_computed=[],
    )  # fmt: skip
    said = text.split("The interval is the 95% interval")[1].split("The conclusion")[0]
    assert ("bootstrap over the independent units on the sealed rows" in said) == (part == "sealed")
    assert ("development rows" in said) == (part == "development")


def test_each_fold_shows_the_share_of_positives_a_guess_scores_beside_each_model():
    from logos_execution.results import GUESS, _arms

    scores = {"configs": {
        "C1": [{"repeat": 0, "fold": i, "average_precision": ap, "prevalence": share}
               for i, (ap, share) in enumerate([(0.05, 0.04), (0.20, 0.14)])],
        "C2": [{"repeat": 0, "fold": i, "average_precision": ap, "prevalence": share}
               for i, (ap, share) in enumerate([(0.04, 0.04), (0.18, 0.14)])],
    }}  # fmt: skip
    arms = _arms(scores, ["average_precision"], {"C1": "line", "C2": "forest"})
    guess = next(a for a in arms if a.config == GUESS)
    assert guess.by_fold == [0.04, 0.14] and abs(guess.value - 0.09) < 1e-9
    p, result, (one,) = _read(8)
    text = render(
        held={"title": "T"}, products=[], protocols={"D-H1": p}, readings=[one], deviations=[],
        conclusions={}, not_computed=[],
        arms=[("H1", "development", a) for a in arms],
    )  # fmt: skip
    table = text.split("fold by fold")[1]
    assert "| 2 | 0.14 | 0.2 | 0.18 |" in table


def test_a_run_fork_of_a_design_read_over_origins_is_read_beside_the_main_one():
    from logos_design.model import Fork

    from logos_execution.evidence import corrected_t
    from logos_execution.forks import read_forks

    p = _protocols()["D-H1"]
    p = p.model_copy(update={
        "validation": p.validation.model_copy(update={"scheme": "rolling_origin"}),
        "forks": [Fork(id="other_seeds", name="other seeds", change="x", why="x",
                       source="standard")],
    })  # fmt: skip

    def result(diffs):
        item = Item(key="C2-C1", kind="comparison", metric="average_precision", compared="C2",
                    reference="C1", label="forest minus line",
                    evidence=corrected_t(diffs, 0.25))  # fmt: skip
        return Result(design="D-H1", member="H1", part="development", question_type="predict",
                      items=[item], rows=1000, environment=None, hashes={})  # fmt: skip

    main, fork = result([-0.01, 0.0, 0.01]), result([-0.02, 0.01, 0.02])
    (one,) = read_forks(
        p, design="D-H1", member="H1", part="development", main=main,
        main_conclusions={"C2-C1": None}, runs={"other_seeds": fork}, alpha=0.05,
    )  # fmt: skip
    assert one.fork == "other_seeds" and one.decision is not None and one.item
