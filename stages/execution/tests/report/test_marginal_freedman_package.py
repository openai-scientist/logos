"""A plan that registers the Freedman-Lane branch computes the row in the run and the package
reports it as a check; the average marginal effect of a logistic main result sits in its primary
comparison and a linear one has none."""

import numpy as np
import pytest
from logos_contract.artifacts import ExperimentResultPackage, check_result_package

from logos_execution import handoff
from logos_execution.data.results import program_result
from logos_execution.report.result_package import build_package, result_package
from logos_execution.workspace import lock_of, mapping, plan_of, snapshot_of
from tests.data.test_marginal_freedman import logistic_card, logistic_frame, logistic_program
from tests.support import world
from tests.unit.test_branches import tree


@pytest.fixture(scope="module")
def done(tmp_path_factory):
    ctx, ws = world.prepared(world.build(tmp_path_factory.mktemp("lane"), if_then=tree()))
    world.call(ctx, ws, "request_unseal")
    return ctx, ws


def package_of(ws, bundle=None) -> ExperimentResultPackage:
    package = result_package(
        plan_of(ws),
        lock_of(ws),
        snapshot_of(ws),
        bundle or handoff.build_bundle(ws),
        mapping(ws, "run_record"),
    )
    assert package is not None
    return package


def test_the_run_computes_the_freedman_lane_row_of_the_linear_main_program_only(done):
    ctx, ws = done
    assert set(ctx.platform.entries) >= {"H1-freedman-lane"}
    assert "H2-freedman-lane" not in ctx.platform.entries  # H2 is a mean difference
    row = ctx.platform.entries["H1-freedman-lane"].result
    assert row["kind"] == "freedman_lane" and row["estimate"] is None
    assert row["freedman_lane"]["status"] == "computed"
    assert row["freedman_lane"]["permutations"] == 12  # the test settings' permutation count


def test_the_package_reports_the_row_as_a_check_and_a_linear_result_has_no_marginal_effect(done):
    _, ws = done
    body = build_package(ws)
    package = ExperimentResultPackage.model_validate(body)
    assert check_result_package(package) == []
    (check,) = [c for c in package.results.checks if c.check_id == "H1-freedman-lane"]
    assert check.analysis_id == "H1-analysis" and check.status in {"met", "violated"}
    assert "permutation p" in check.evidence
    assert "marginal_effect" not in str(body["results"]["comparisons"])


def test_a_logistic_main_result_puts_its_marginal_effect_in_the_primary_comparison(done):
    _, ws = done
    frame = logistic_frame()
    margin = program_result(
        logistic_program(), logistic_card(), frame, np.ones(len(frame), dtype=bool), 3, 5
    )["marginal_effect"]
    bundle = handoff.build_bundle(ws)
    changed = [
        {**r, "marginal_effect": margin} if r["experiment_id"] == "H1-main" else r
        for r in bundle.confirmatory_results
    ]
    package = package_of(ws, bundle.model_copy(update={"confirmatory_results": changed}))
    primary = {c.comparison_id: c for c in package.results.comparisons if c.role == "primary"}
    assert primary["H1-main"].marginal_effect.value == pytest.approx(margin["value"])
    assert primary["H1-main"].marginal_effect.kind == "difference"
    assert primary["H2-main"].marginal_effect is None
