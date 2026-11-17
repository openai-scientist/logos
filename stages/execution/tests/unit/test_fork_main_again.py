"""A fork that keeps every row its main program analyses and changes nothing else is the main
program again: it is not computed and not cited as a robustness check. The rows come from the dry
runs, which hold no result."""

import pytest

from logos_execution import programs
from tests.report import support as s

FORK_ID = "H1-fork-trim_exposure"


def _trim(plan, cut=16.0, **change):
    main = plan.hypotheses[0]["program"]
    population = [
        *(main.get("population") or []),
        {"variable": main["exposure"][0], "levels": [], "min": None, "max": cut},
    ]
    program = {
        **main,
        "experiment_id": FORK_ID,
        "plan_section": "Hypothesis H1 robustness",
        "role": "exploratory",
        "population": population,
        **change,
    }
    return programs.Slot(1, FORK_ID, "H1", programs.FORK, programs.ROBUSTNESS, program, None, ())


def _runs(main_rows, fork_rows):
    def run(rows):
        return {
            "steps": [{"step": "part", "rows": 17757}, {"step": "complete cases", "rows": rows}]
        }

    return {"H1-main": run(main_rows), FORK_ID: run(fork_rows)}


def test_a_trim_that_removes_no_row_is_the_main_program_again():
    plan = s.plan()
    why = programs.main_again(plan, _runs(17444, 17444), _trim(plan))
    assert why is not None
    assert "removes none of the 17444 rows that H1-main analyses" in why
    assert "not a robustness check" in why


def test_the_fork_is_not_derived_so_it_is_never_computed(monkeypatch):
    plan = s.plan()
    monkeypatch.setattr(programs, "plan_of", lambda _ws: plan)
    monkeypatch.setattr(programs, "mapping", lambda _ws, name: _runs(17444, 17444))
    with pytest.raises(programs.NotDerived, match="the main program again"):
        programs.resolve(None, None, _trim(plan))


def test_a_trim_that_removes_rows_is_computed():
    # positive control of the rule above: one row fewer is another set of rows
    plan = s.plan()
    assert programs.main_again(plan, _runs(17444, 17443), _trim(plan)) is None


def test_a_fork_that_changes_more_than_the_rows_is_computed_even_on_the_same_rows():
    plan = s.plan()
    other = _trim(plan, covariates=[])
    assert programs.main_again(plan, _runs(17444, 17444), other) is None


def test_without_exact_row_counts_the_fork_is_computed():
    plan = s.plan()
    hidden = _runs(17444, 17444)
    hidden[FORK_ID]["steps"][-1]["rows"] = "<5"
    assert programs.main_again(plan, hidden, _trim(plan)) is None
    assert programs.main_again(plan, {}, _trim(plan)) is None
