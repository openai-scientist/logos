"""What a blind reader found the report left out: too few independent units to confirm on, a gain
the scale has no room for, and a locked analysis that disagrees with the main one."""

from __future__ import annotations

import pytest
from test_family_run import _protocols

from logos_execution.evidence import bootstrap, fewest_units
from logos_execution.family import Member, before_seal, no_room, read_family, with_forks
from logos_execution.forks import ForkReading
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
    assert ("independent units" in " ".join(one.reasons)) == (level == "exploration")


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
