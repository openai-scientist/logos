"""What a blind reader found the report left out: too few independent units to confirm on, a gain
the scale has no room for, and a locked analysis that disagrees with the main one."""

from __future__ import annotations

import pytest
from test_family_run import _protocols

from logos_execution.answer import answers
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
from logos_execution.label import label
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
        title="T", products=[], protocols={"D-H1": p}, readings=[one], deviations=[],
        conclusions={}, limitations=[], not_computed=[], forks=[fork],
    )  # fmt: skip
    results, ours = text.split("## 3. Results")[1], text.split("## 6. ")[1]
    assert "fragile" in results.split("## 4.")[0] and "fragile" in ours


def test_the_first_lines_say_when_the_analyses_beside_the_number_conclude_otherwise():
    """A live report opened on 1,573 while the fair comparisons, far below, said about zero."""
    p, _, readings = _read(100)
    key = readings[0].key
    d = readings[0].decision

    def beside(name: str, at: float, holds: bool) -> ForkReading:
        return ForkReading(
            design="D-H1", member="H1", part="sealed", fork=name, name=name, kind="run",
            key=key.rsplit("/", 1)[-1], holds=holds,
            decision=d.model_copy(update={"estimate": at, "interval": (at - 1, at + 1)}),
        )  # fmt: skip

    def top(forks) -> str:
        return render(
            title="T", products=[], protocols={"D-H1": p}, readings=readings, deviations=[],
            conclusions={}, limitations=[], not_computed=[], forks=forks,
            answers=answers({"D-H1": p}, {"D-H1": "H1"}, readings, {}),
        ).split("## 1.")[0]  # fmt: skip

    held = beside("same", d.estimate, True)
    said = top(iter([held, beside("near", 2.0, False), beside("far", -51.0, False)]))
    assert "2 of the 3 analyses" in said and "(far) gives -51" in said
    assert "Do not read this number alone" not in top([held])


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


def test_a_test_changed_after_the_reading_lowers_the_claim_and_keeps_the_numbers():
    _, _, readings = _read(100)
    assert readings[0].level == "confirmation"
    (one,) = after_reading(readings, {"D-H1": 1})
    assert one.level == "exploration" and one.decision == readings[0].decision
    assert "after the results were read" in one.reasons[0]
    assert after_reading(readings, {"other": 1}) == readings


def test_a_data_limit_on_predictors_is_run_by_code_without_them():
    from logos_design.model import DataLimit, Fork

    from logos_execution.forks import plan_of

    p = _protocols()["D-H1"]
    kept, dropped = p.features[0], p.features[1]
    data = p.data.model_copy(update={"limitations": [
        DataLimit(id="L1", kind="finding", text="codes unknown", columns=[dropped]),
    ]})  # fmt: skip
    fork = Fork(id="limit:L1", name="Without the limit L1", change="x", why="x",
                source="limitation")  # fmt: skip
    (variant,) = variants(p.model_copy(update={"forks": [fork], "data": data}))
    assert variant.kind == "run" and variant.drop == (dropped,)
    plan = {"features": list(p.features), "configs": [{"id": "C1", "columns": [kept, dropped]}]}
    ran = plan_of(p, variant, plan)
    assert dropped not in ran["features"] and kept in ran["features"]
    assert ran["configs"][0]["columns"] == [kept]


@pytest.mark.parametrize("part", ["development", "sealed"])
def test_the_interval_is_said_by_the_methods_of_the_rows_that_ran(part):
    p, _, (one,) = _read(8)
    one = one.model_copy(update={"part": part})
    text = render(
        title="T", products=[], protocols={"D-H1": p}, readings=[one], deviations=[],
        conclusions={}, limitations=[], not_computed=[],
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
        title="T", products=[], protocols={"D-H1": p}, readings=[one], deviations=[],
        conclusions={}, limitations=[], not_computed=[],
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
