"""Which of the critic's notes stop a design: code decides, from its own checks (``holds``)."""

from __future__ import annotations

from types import SimpleNamespace as N

from management.workspace.design.critic import code_saw, holds


def _protocol(
    leakage=(), roles=("baseline",), rule="Conclude a gain beyond 0.01.", question="compare_methods"
):
    return N(
        question_type=question,
        dry_run=N(leakage=[N(code=c, status=s, detail=f"{c} read") for c, s in leakage])
        if leakage
        else None,
        matrix=[N(role=r) for r in roles],
        analysis=N(rule=N(text=rule)),
    )


def test_a_rule_code_saw_holding_does_not_stop_the_design():
    checked = _protocol([("L3.1", "not_applicable"), ("L3.2", "pass"), ("L1.1", "pass"),
                         ("L1.2", "pass"), ("L2", "pass")])  # fmt: skip
    assert all(holds(checked, r) for r in
               ("time_order", "units_whole", "learning_in_folds", "no_leaking_columns",
                "baseline", "rule_before_results"))  # fmt: skip


def test_a_rule_code_could_not_check_or_saw_failing_stops_it():
    assert not holds(_protocol(), "time_order")  # no dry run yet
    assert not holds(_protocol([("L3.2", "fail")]), "units_whole")
    assert not holds(_protocol([("L1.1", "pass"), ("L1.2", "warn")]), "learning_in_folds")
    assert not holds(_protocol(roles=("compared",)), "baseline")
    # two groups are each other's reference: a live plan was stopped for a baseline it cannot have
    assert holds(_protocol(roles=("estimate",), question="compare_groups"), "baseline")
    assert not holds(_protocol(rule=" "), "rule_before_results")


def test_a_note_on_a_rule_code_saw_holding_carries_what_code_found():
    checked = _protocol([("L1.1", "pass"), ("L1.2", "pass")])
    assert code_saw(checked, "learning_in_folds") == "L1.1 pass: L1.1 read; L1.2 pass: L1.2 read"
    assert code_saw(checked, "baseline") == ""


def _exploration(late=(), units=()):
    column = N(name="study_hours", forbidden=False, measured_after_outcome="study_hours" in late)
    return N(
        question_type="explore",
        dry_run=None,
        matrix=[N(role="estimate")],
        analysis=N(rule=N(text="Screen the relations.")),
        variables=[N(column="study_hours", use="feature")],
        data=N(columns=[column], constrained=lambda _kind: list(units)),
    )


def test_an_exploration_has_no_dry_run_and_is_read_from_its_plan():
    plan = _exploration()
    assert all(holds(plan, r) for r in ("time_order", "units_whole", "learning_in_folds",
                                        "no_leaking_columns", "baseline"))  # fmt: skip
    # the way to settle a repeated identifier is told where the note is read
    assert "Data preparation" in code_saw(plan, "units_whole")
    assert "Data preparation" not in code_saw(_exploration(units=("unit",)), "units_whole")


def test_a_late_column_still_stops_an_exploration():
    assert not holds(_exploration(late=("study_hours",)), "no_leaking_columns")
