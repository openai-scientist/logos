"""Every program of the locked plan has exactly one layer-1 line in the bundle: a program with no
verdict is a ``not_computed`` line with the code ``not_posted``, never silently absent."""

from __future__ import annotations

import pytest

from logos_execution import handoff
from logos_execution.report.assessment import locked_programs
from logos_execution.workspace import listing, put
from tests.support import world


@pytest.fixture(scope="module")
def unsealed(tmp_path_factory):
    ctx, ws = world.prepared(world.build(tmp_path_factory.mktemp("manifest")))
    world.call(ctx, ws, "request_unseal")
    return ws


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
