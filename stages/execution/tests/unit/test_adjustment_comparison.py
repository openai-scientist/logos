"""The comparison forks of the adjustment set: computed and posted before the unseal, read after it,
and never the verdict."""

import typing

import numpy as np
import pandas as pd
import pytest
from logos_contract.artifacts.evidence import EvidenceRecord
from logos_contract.handoff import AnalysisPlan

from logos_execution import handoff
from logos_execution.data.results import program_result
from logos_execution.report.grade import grade
from logos_execution.report.judge import (
    ADJUSTMENT_DEPENDENT,
    adjustment_comparisons,
    depends_on_adjustment,
    flags,
    fork_verdict,
    judge,
    verdict_moves,
)
from logos_execution.report.records import wire_flags
from logos_execution.report.render import results_md
from logos_execution.workspace import mapping
from tests.data.builders import program, survey_card
from tests.report import support as s
from tests.support import world

NAMES = ("no_adjustment", "wide_adjustment")


@pytest.fixture(scope="module")
def done(tmp_path_factory):
    ctx, ws = world.prepared(world.build(tmp_path_factory.mktemp("cmp"), comparison=True))
    world.call(ctx, ws, "request_unseal")
    return ctx, ws


def _plan_with_comparisons() -> AnalysisPlan:
    raw = s.plan_json()
    main = raw["hypotheses"][0]["program"]
    for name, covariates in (("no_adjustment", []), ("wide_adjustment", ["age", "site"])):
        fork = {**main, "experiment_id": f"H1-fork-{name}", "covariates": covariates}
        raw["robustness"]["H1"]["forks"].append(
            {"name": name, "change": "comparison", "program": fork, "comparison": "adjustment_set"}
        )
    return AnalysisPlan.model_validate(raw)


def test_the_comparison_forks_are_posted_before_the_unseal_and_only_a_receipt_stays(done):
    ctx, ws = done
    envelope = mapping(ws, "envelope")
    for name in NAMES:
        entry = f"H1-fork-{name}"
        assert envelope[entry]["envelope"] == "robustness"
        assert entry in ctx.platform.entries
    assert not set(world.keys(envelope)) & {"value", "ci_low", "ci_high", "p_value", "estimate"}


def test_the_report_states_the_planned_set_and_both_comparisons(done):
    _, ws = done
    bundle = handoff.build_bundle(ws)
    text = results_md(bundle, AnalysisPlan.model_validate(ws.get("plan")))
    section = text.split("## H1", 1)[1].split("## H2", 1)[0]
    assert "Adjustment sets (comparisons, never the verdict" in section
    for label in ("Planned set (1 covariate)", "no_adjustment (0 covariates)"):
        assert f"- {label}: estimate" in section
    assert "- wide_adjustment (2 covariates): estimate" in section
    assert "H2" not in section.split("Adjustment sets", 1)[1].split("Flags:", 1)[0]


def test_a_comparison_fork_raises_no_not_robust_and_the_verdict_does_not_move():
    plan = _plan_with_comparisons()
    results = {
        "H1-main": s.result("H1-main", "H1", s.SUPPORTED),
        "H1-fork-no_adjustment": s.result(
            "H1-fork-no_adjustment", "H1", s.CONTRADICTED, kind="fork"
        ),
    }
    without = {k: v for k, v in results.items() if v["kind"] != "fork"}
    assert judge(plan, results) == judge(plan, without)
    verdict = fork_verdict(plan, results["H1-fork-no_adjustment"])
    assert verdict["comparison"] is True and verdict["verdict"] == "contradicted"
    assert flags("H1", "supported", results["H1-main"], [verdict], None, 0.05) == []


def _frame(confounded: bool, n: int = 3000, seed: int = 4) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    age = rng.normal(0, 1, n)
    chance = 1 / (1 + np.exp(-2 * age)) if confounded else np.full(n, 0.5)
    group = np.where(rng.random(n) < chance, "b", "a")
    effect = 0.0 if confounded else 0.8
    y = effect * (group == "b") + 0.9 * age + rng.normal(0, 1, n)
    site = rng.choice(["n", "s", "e"], n)
    return pd.DataFrame({"group": group, "age": age.round(3), "y": y.round(4), "site": site})


def _flag_on_no_adjustment(frame: pd.DataFrame) -> bool:
    keep = np.ones(len(frame), dtype=bool)
    card = survey_card()
    main = program_result(program(covariates=["age"]), card, frame, keep, seed=3, permutation_k=0)
    fork = program_result(
        program("H1-fork-no_adjustment", covariates=[]), card, frame, keep, seed=4, permutation_k=0
    )
    return depends_on_adjustment(main, [("no_adjustment", fork)])


def test_a_real_confounder_raises_the_flag_on_no_adjustment():
    assert _flag_on_no_adjustment(_frame(confounded=True))


def test_a_table_without_a_confounder_does_not_raise_it():
    assert not _flag_on_no_adjustment(_frame(confounded=False))


def test_the_flag_needs_an_estimate_outside_the_interval():
    main = s.result("H1-main", "H1", s.estimate(0.5, 0.3, 0.7, 0.001))

    def other(value):
        return [("no_adjustment", s.result("f", "H1", s.estimate(value, 0.0, 1.0, 0.1)))]

    assert not depends_on_adjustment(main, other(0.4))
    assert depends_on_adjustment(main, other(0.9))  # outside the interval, same sign
    assert depends_on_adjustment(main, other(-0.1))  # the other sign is outside this interval
    low = s.result("H1-main", "H1", s.estimate(0.05, -0.2, 0.3, 0.6))
    assert not depends_on_adjustment(low, other(0.1))  # inside the interval, same sign
    assert not depends_on_adjustment(low, other(-0.1))  # noise around zero, inside the interval
    assert depends_on_adjustment(low, [("x", s.result("f", "H1", s.estimate(-0.5, -1, 0, 0.1)))])
    assert not depends_on_adjustment(main, [("x", s.result("f", "H1", None, kind="fork"))])
    assert not depends_on_adjustment(s.result("H1-main", "H1", None), other(0.4))


def test_the_flag_loses_no_grade_point_and_keeps_the_next_step(done):
    _, ws = done
    assert grade("supported", [ADJUSTMENT_DEPENDENT], False, False)["points"] == 4
    plan = _plan_with_comparisons()
    results = {"H1-fork-no_adjustment": s.result("H1-fork-no_adjustment", "H1", s.SUPPORTED)}
    assert [n for n, _ in adjustment_comparisons(plan, "H1", results)] == ["no_adjustment"]
    verdicts = {
        v["hypothesis_id"]: v for v in ws.get("verdicts") if v["experiment_id"].endswith("main")
    }
    assert verdicts["H1"]["next_step"] == "write_paper"


def test_a_record_holds_only_flags_the_wire_allows():
    allowed = typing.get_args(typing.get_args(EvidenceRecord.model_fields["flags"].annotation)[0])
    assert ADJUSTMENT_DEPENDENT not in allowed and "not_robust" in allowed
    assert wire_flags({"flags": [ADJUSTMENT_DEPENDENT, "not_robust"]}) == ["not_robust"]


def test_a_verdict_that_moves_under_a_comparison_set_is_found():
    assert verdict_moves("supported", [{"verdict": "trivial"}])
    assert verdict_moves("equivalent", [{"verdict": "supported"}])
    assert not verdict_moves("equivalent", [{"verdict": "trivial"}])
    assert not verdict_moves("supported", [{"verdict": "supported"}])
    assert not verdict_moves("supported", [{"verdict": "not_computed"}])
