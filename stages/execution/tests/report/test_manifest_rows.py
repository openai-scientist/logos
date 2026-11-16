"""Every program of the locked plan has exactly one layer-1 line in the bundle: a program with no
verdict is a ``not_computed`` line with the code ``not_posted``, never silently absent."""

from __future__ import annotations

import pytest

from logos_execution import handoff
from logos_execution.report.assessment import locked_programs, unposted_rows, with_layers
from logos_execution.report.judge import fork_verdict, judge
from logos_execution.workspace import listing, put
from tests.report import support as s
from tests.support import world


def full_verdicts(plan):
    """A verdict for each locked program of the fixture plan: the main programs, the forks and the
    validations."""
    results = {}
    for experiment_id, hid, kind in locked_programs(plan):
        results[experiment_id] = s.result(
            experiment_id,
            hid,
            s.SUPPORTED if kind == "main" else s.estimate(0.7, 0.5, 0.9, 0.003),
            kind={"main": "main", "fork": "fork", "validation": "validation"}[kind],
        )
    verdicts = judge(plan, results)
    others = [fork_verdict(plan, r) for r in results.values() if r["kind"] != "main"]
    return [*verdicts, *others], results


def test_the_locked_programs_are_the_mains_the_forks_and_the_validations():
    plan = s.plan()
    kinds = {kind for _, _, kind in locked_programs(plan)}
    assert kinds == {"main", "fork", "validation"}


def test_a_run_with_a_verdict_for_every_program_gets_no_extra_line():
    plan = s.plan()
    verdicts, results = full_verdicts(plan)
    assert unposted_rows(plan, verdicts, [], []) == []
    layered = with_layers(plan, verdicts, results, [], [])
    assert sorted(v["experiment_id"] for v in layered) == sorted(
        i for i, _, _ in locked_programs(plan)
    )


def test_a_fork_whose_verdict_is_gone_still_has_one_not_computed_line():
    plan = s.plan()
    verdicts, results = full_verdicts(plan)
    gone = next(i for i, _, kind in locked_programs(plan) if kind == "fork")
    kept = [v for v in verdicts if v["experiment_id"] != gone]
    rows = [
        *with_layers(plan, kept, {k: r for k, r in results.items() if k != gone}, [], []),
        *unposted_rows(plan, kept, [], [], {gone: "the program was never posted"}),
    ]
    assert sorted(r["experiment_id"] for r in rows) == sorted(
        i for i, _, _ in locked_programs(plan)
    )
    (line,) = [r for r in rows if r["experiment_id"] == gone]
    assert line["verdict"] == "not_computed"
    assert line["execution_status"] == {
        "state": "not_computed",
        "code": "not_posted",
        "reason": "the program was never posted",
    }
    assert all("execution_status" in r for r in rows)


def test_a_run_that_ended_before_the_unseal_judges_nothing_and_gets_no_line():
    plan = s.plan()
    assert unposted_rows(plan, [], [], ["the lock does not match"]) == []
    verdicts, _ = full_verdicts(plan)
    assert unposted_rows(plan, verdicts[:1], [], ["the lock does not match"]) == []


@pytest.fixture(scope="module")
def unsealed(tmp_path_factory):
    ctx, ws = world.prepared(world.build(tmp_path_factory.mktemp("manifest")))
    world.call(ctx, ws, "request_unseal")
    return ws


def test_the_bundle_of_a_run_lists_each_judged_program_once(unsealed):
    ids = [v["experiment_id"] for v in handoff.layered_verdicts(unsealed)]
    assert len(ids) == len(set(ids))
    assert {
        i for i, _, kind in locked_programs(handoff.plan_of(unsealed)) if kind != "validation"
    } <= set(ids)
    assert all("execution_status" in v for v in handoff.layered_verdicts(unsealed))


def test_the_bundle_keeps_a_line_for_a_fork_that_lost_its_verdict(unsealed):
    plan = handoff.plan_of(unsealed)
    fork = next(i for i, _, kind in locked_programs(plan) if kind == "fork")
    verdicts = listing(unsealed, "verdicts")
    try:
        put(unsealed, "verdicts", [v for v in verdicts if v["experiment_id"] != fork])
        rows = handoff.layered_verdicts(unsealed)
        (line,) = [r for r in rows if r["experiment_id"] == fork]
        assert line["execution_status"]["state"] == "not_computed"
        assert line["execution_status"]["code"] == "not_posted"
        assert line["execution_status"]["reason"]
        ids = [r["experiment_id"] for r in rows]
        assert len(ids) == len(set(ids))
    finally:
        put(unsealed, "verdicts", verdicts)
