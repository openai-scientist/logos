"""Which of the critic's notes stop a design: code decides, from its own checks (``fails``)."""

from __future__ import annotations

from types import SimpleNamespace as N

from management.workspace.design.critic import code_saw, fails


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
    assert not any(fails(checked, r) for r in
                   ("time_order", "units_whole", "learning_in_folds", "no_leaking_columns",
                    "baseline", "rule_before_results"))  # fmt: skip


def test_only_a_check_of_code_that_failed_stops_it():
    assert not fails(_protocol(), "time_order")  # no dry run yet: an open note, not a stop
    assert "not run yet" in code_saw(_protocol(), "time_order")
    assert not fails(_protocol([("L1.1", "pass"), ("L1.2", "warn")]), "learning_in_folds")
    assert fails(_protocol([("L3.2", "fail")]), "units_whole")
    assert fails(_protocol(roles=("compared",)), "baseline")
    # two groups are each other's reference: a live plan was stopped for a baseline it cannot have
    assert not fails(_protocol(roles=("estimate",), question="compare_groups"), "baseline")
    assert fails(_protocol(rule=" "), "rule_before_results")


def test_a_note_on_a_rule_code_saw_holding_carries_what_code_found():
    checked = _protocol([("L1.1", "pass"), ("L1.2", "pass")])
    assert code_saw(checked, "learning_in_folds") == "L1.1 pass: L1.1 read; L1.2 pass: L1.2 read"
    assert code_saw(checked, "baseline") == ""
