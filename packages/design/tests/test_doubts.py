"""A doubt the data stage hands on ends in the plan: tried, or said with why not."""

from __future__ import annotations

from dataclasses import replace
from typing import get_args

from test_inputs import AGG, _design, gpa_input

from logos_design import fill
from logos_design.brief import brief
from logos_design.model import Converted, DataLimit, ForkOff, OwnMethod, RivalCheck

FAR = DataLimit(id="finding-1", kind="finding_open", columns=["gpa_cuoi_nam"],
                text="out of range in gpa_cuoi_nam: 14 values above 10")  # fmt: skip
OTHER = DataLimit(id="finding-2", kind="finding_open", text="spellings in town", columns=["town"])


def _made(*checks: RivalCheck, left_out: list[int] | None = None, in_doubt=None, **decided):
    _, question, data, decisions, _ = _design(gpa_input())
    data = data.model_copy(update={"limitations": [FAR, OTHER]})
    decisions = decisions.model_copy(update={"rival_checks": list(checks), **decided})
    by = {c.filter.model_dump_json(): left_out for c in checks if c.filter} if left_out else None
    made = fill(question, data, decisions, aggregates=replace(
        AGG, left_out=by, in_doubt={"finding-1": dict.fromkeys(by, in_doubt)} if in_doubt else None
    ))  # fmt: skip
    return {r.statement: r for r in made.protocol.rivals}, made.protocol


def test_a_doubt_on_a_column_the_answer_reads_stands_in_the_plan_until_it_is_tried():
    rivals, _ = _made()
    assert not rivals[FAR.text].testable and OTHER.text not in rivals
    why = "The registrar says these are typing errors."
    rivals, _ = _made(RivalCheck(rival="finding-1", kind="none", why_not=why))
    assert (rivals[FAR.text].testable, rivals[FAR.text].why_not) == (False, why)


def test_a_doubt_about_rows_data_converted_is_tried_on_the_values_as_recorded():
    """1227-202941-3645 converted 1,031 prices, promised the unconverted comparison and could not
    run it: its plan said the doubt was not tried."""
    rows = [[{"column": "gpa_cuoi_nam", "op": ">", "value": 10}]]
    about = FAR.model_copy(update={"rows": DataLimit(**FAR.model_dump(exclude={"rows"}),
                                                     rows=rows).rows})  # fmt: skip
    other = OTHER.model_copy(update={"columns": ["gpa_cuoi_nam"]})
    _, question, data, decisions, _ = _design(gpa_input())

    def plan(converted: str, **decided):
        held = data.model_copy(update={
            "limitations": [about, other],
            "converted": [Converted(column=converted, factor=0.1, above=10)],
        })  # fmt: skip
        return fill(question, held, decisions.model_copy(update=decided), aggregates=AGG).protocol

    made = plan("gpa_cuoi_nam")
    found = {r.statement: r for r in made.rivals}
    assert found[FAR.text].testable and found[FAR.text].fork == "as_recorded:gpa_cuoi_nam"
    assert not found[OTHER.text].testable  # another doubt on the column is not tried by it
    assert [f.kept for f in made.forks if f.id == "as_recorded:gpa_cuoi_nam"] == [True]
    # a doubt about the low end too is tried at one end alone
    about = about.model_copy(update={"rows": DataLimit(**about.model_dump(exclude={"rows"}), rows=[
        *rows, [{"column": "gpa_cuoi_nam", "op": "<", "value": 0}]]).rows})  # fmt: skip
    both = {r.statement: r for r in plan("gpa_cuoi_nam").rivals}[FAR.text]
    assert not both.testable
    about = FAR.model_copy(update={"rows": rows and DataLimit(
        **FAR.model_dump(exclude={"rows"}), rows=rows).rows})  # fmt: skip
    # left out by the researcher: nothing tries the doubt
    off = plan("gpa_cuoi_nam", forks_off=[ForkOff(id="as_recorded:gpa_cuoi_nam", reason="asked")])
    assert not {r.statement: r for r in off.rivals}[FAR.text].testable
    # a column the main number does not read
    assert not [f for f in plan("town").forks if f.id.startswith("as_recorded:")]


def test_a_check_that_leaves_out_no_row_tries_nothing():
    """The plan of 1227-133939-5ea0 answered "unusually large prices" by the rows above 0, which
    left out four prices of 0: how many a check leaves out is said."""
    every = RivalCheck.model_validate(
        {
            "rival": "finding-1",
            "kind": "restrict",
            "filter": {"column": "gpa_cuoi_nam", "op": ">", "value": 0},
        }
    )
    some = every.model_copy(
        update={"filter": every.filter.model_copy(update={"op": "<=", "value": 10})}
    )
    rivals, plan = _made(every, left_out=[0, 400])
    assert not rivals[FAR.text].testable and "tries nothing" in rivals[FAR.text].how
    assert not [f for f in plan.forks if f.source == "rival" and "gpa_cuoi_nam" in f.name]
    rivals, plan = _made(some, left_out=[14, 400])
    assert rivals[FAR.text].testable and "leaves out 14 of 400 open rows" in rivals[FAR.text].how
    assert [f for f in plan.forks if f.source == "rival" and "gpa_cuoi_nam" in f.name]


def test_a_check_that_keeps_the_rows_in_doubt_does_not_try_the_doubt():
    """1227-133939-5ea0: the check left out one row, and none of the 836 prices in doubt."""
    check = RivalCheck.model_validate({
        "rival": "finding-1", "kind": "restrict",
        "filter": {"column": "gpa_cuoi_nam", "op": ">", "value": 0}})  # fmt: skip
    rivals, plan = _made(check, left_out=[1, 400], in_doubt=[0, 14])
    assert not rivals[FAR.text].testable and "all of the 14 open rows" in rivals[FAR.text].how
    rivals, plan = _made(check, left_out=[15, 400], in_doubt=[14, 14])
    assert rivals[FAR.text].in_doubt == [14, 14] and "14 of the 14 in doubt" in rivals[FAR.text].how
    # an explanation of another source, on the same column, is told of them and not judged by them
    other = check.model_copy(update={"rival": "Very large grades move the average"})
    rivals, _ = _made(other, left_out=[1, 400], in_doubt=[0, 14])
    assert rivals[other.rival].testable and "0 of the 14 in doubt" in rivals[other.rival].how


def test_two_explanations_told_apart_by_one_analysis_share_it():
    check = RivalCheck.model_validate({
        "rival": "finding-1", "kind": "restrict",
        "filter": {"column": "gpa_cuoi_nam", "op": "<=", "value": 10}})  # fmt: skip
    other = check.model_copy(update={"rival": "Some grades are typing errors"})
    rivals, plan = _made(other, check)
    (fork,) = [f for f in plan.forks if f.source == "rival" and "gpa_cuoi_nam" in f.name]
    assert {rivals[FAR.text].fork, rivals[other.rival].fork} == {fork.id}
    assert FAR.text in fork.why and other.rival in fork.why
    # turned off for one, it is off for both, and the plan says so of each
    rivals, _ = _made(other, check, forks_off=[ForkOff(id=fork.id, reason="Not worth its rows.")])
    ends = {(rivals[r].testable, rivals[r].why_not) for r in (FAR.text, other.rival)}
    assert ends == {(False, "Not worth its rows.")}


def test_a_doubt_keeps_its_check_and_the_others_their_names_on_newer_data():
    mine = RivalCheck(rival="My own idea", kind="none")
    gone = RivalCheck(rival="finding-9f", kind="none", why_not="Settled since.")
    rivals, plan = _made(mine, gone)
    assert "finding-9f" not in rivals and "My own idea" in rivals
    every = RivalCheck.model_validate({
        "rival": "finding-1", "kind": "restrict",
        "filter": {"column": "gpa_cuoi_nam", "op": "<=", "value": 10}})  # fmt: skip
    fewer = every.model_copy(update={"filter": every.filter.model_copy(update={"value": 9})})
    rivals, plan = _made(every, fewer)
    ids = [f.id for f in plan.forks if f.source == "rival" and "gpa_cuoi_nam" in f.name]
    assert ids == ["rival:finding-1", "rival:finding-1:1"]
    assert not _made(every, left_out=[400, 400])[0][FAR.text].testable


def test_a_way_of_the_designs_own_beside_the_main_one_tries_a_doubt():
    """The same plan named its own method as the arm, and was told it was not in the matrix."""
    way = OwnMethod(id="rescaled", kind="estimator", label="Far values in tenths", learns=False,
                    why="Another unit.", code="def estimate(): ...", beside=True)  # fmt: skip
    check = RivalCheck(rival="finding-1", kind="model", arm="own:rescaled")
    rivals, _ = _made(check, own_methods=[way])
    assert rivals[FAR.text].testable and rivals[FAR.text].fork == "own:rescaled"
    assert not _made(check)[0][FAR.text].testable


def test_the_page_says_every_way_an_explanation_may_end():
    """1227-173043-27ca: a check of kind "none" broke the page of the plan."""
    way = {"adjust_for": {"column": "thu_nhap_gd"}, "none": {"why_not": "Nobody can tell."},
           "restrict": {"filter": {"column": "gpa_cuoi_nam", "op": "<=", "value": 10}},
           "negative_control_outcome": {"column": "nam_hoc"},
           "model": {"arm": "own:x"}}  # fmt: skip
    assert set(way) == set(get_args(RivalCheck.model_fields["kind"].annotation))
    checks = [RivalCheck.model_validate({"rival": k, "kind": k} | v) for k, v in way.items()]
    _, plan = _made(*checks)
    page = str(brief(plan, alone=["rival_checks"]))
    assert "“none”: not tried: Nobody can tell" in page
