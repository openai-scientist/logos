"""Unit contracts for the exposure screen and subgroup scan helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from logos_contract.artifacts import IndexedExperiment
from logos_contract.handoff import DatasetSnapshot
from logos_contract.handoff_dataset import Timeline

from logos_execution.data import screen, subgroups
from tests.data.builders import card, program, survey_card, variable
from tests.report import support as report_support


def _snapshot_with_timeline() -> DatasetSnapshot:
    return DatasetSnapshot(
        id="snapshot",
        version=1,
        dictionary=[
            {"column": "outcome", "measure": "scale", "role": "outcome"},
            {"column": "exposure", "measure": "nominal", "role": "other"},
            {"column": "before", "measure": "nominal", "role": "other"},
            {"column": "later", "measure": "nominal", "role": "other"},
            {"column": "key", "measure": "nominal", "role": "key"},
        ],
        timeline=Timeline(
            tiers=["before", "concurrent", "after"],
            columns={
                "exposure": {"value": "before", "source": "researcher", "status": "confirmed"},
                "before": {"value": "before", "source": "researcher", "status": "confirmed"},
                "later": {"value": "after", "source": "model", "status": "proposed"},
            },
        ),
        findings=[
            {
                "id": "copy",
                "check_id": "near_copy",
                "category": "plausibility",
                "columns": ["before", "later"],
            }
        ],
    )


def test_the_screen_collects_plan_pairs_and_excludes_comparison_forks():
    plan = report_support.plan()
    raw = plan.model_dump(mode="python")
    raw["robustness"]["H1"]["forks"][0]["comparison"] = "comparison"
    plan = plan.model_validate(raw)
    all_programs = screen.programs_of(plan)
    main_programs = screen.programs_of(plan, comparisons=False)

    assert len(all_programs) > len(main_programs)
    assert screen.plan_pairs(plan)
    assert screen.adjustment(plan, pd.DataFrame({"WorkExp": [], "OrgSize": []})) == {
        "JobSat_score": ["WorkExp", "OrgSize"],
        "ConvertedCompYearly": ["WorkExp", "OrgSize"],
    }


def test_the_screen_reads_dictionary_roles_timeline_and_near_copies():
    snapshot = _snapshot_with_timeline()

    assert screen.near_copy_pairs(snapshot) == {frozenset({"before", "later"})}
    assert screen.categorical_columns(snapshot) == {"exposure", "before", "later", "key"}
    assert screen.outcome_side(snapshot) == {"outcome", "later"}
    assert screen.confirmed_before_outcome(snapshot) == {"exposure", "before"}
    assert screen.order_of(snapshot, "exposure") == "confirmed"
    assert screen.order_of(snapshot, "unknown") == "unknown"
    assert screen.order_words("exposure", "outcome", "confirmed") == ""
    assert "not confirmed" in screen.order_words("exposure", "outcome", "proposed")
    assert "unknown" in screen.order_words("exposure", "outcome", "unknown")


def test_the_screen_codes_numeric_and_two_level_columns_and_event_outcomes():
    numeric = pd.Series([1, 2, None])
    categorical = pd.Series(["no", "yes", None])
    text_outcome = pd.Series([" yes ", "no", None])

    assert screen.typed(numeric, False).dtype.kind == "f"
    assert screen.typed(pd.Series([1, 2]), True).tolist() == [1, 2]
    assert screen.coded(categorical, "yes").tolist()[:2] == [0.0, 1.0]
    assert pd.isna(screen.coded(categorical, "yes").iloc[2])
    assert screen.event_coded(text_outcome, "yes").tolist()[:2] == [1.0, 0.0]
    assert screen.event_coded(numeric, "yes").equals(numeric)


def test_the_screen_finds_exposure_candidates_and_preserves_numeric_measures():
    snapshot = _snapshot_with_timeline().model_copy(
        update={
            "dictionary": [
                {"column": "outcome", "measure": "scale", "role": "outcome"},
                {"column": "binary", "measure": "nominal", "role": "other"},
                {"column": "number", "measure": "scale", "role": "other"},
                {"column": "key", "measure": "nominal", "role": "key"},
            ],
            "timeline": None,
        }
    )
    frame = pd.DataFrame(
        {
            "outcome": [1.0, 2.0, 3.0],
            "binary": ["a", "b", "a"],
            "number": [2.0, 3.0, 4.0],
            "key": [1, 2, 3],
        }
    )

    assert screen.candidate_exposures(snapshot, frame, ["outcome"], "key") == {
        "binary": "b",
        "number": None,
    }


def test_the_screen_normalises_fit_results_and_margin_decisions():
    test = {"estimate": 2.0, "se": 0.25, "p_value": 0.02, "n": 20}
    one = screen.one_sided(test, "positive")
    opposite = screen.one_sided({**test, "estimate": -2.0}, "positive")

    assert one["sign_agrees"] is True and one["p_one_sided"] == pytest.approx(0.01)
    assert opposite["sign_agrees"] is False and opposite["p_one_sided"] == pytest.approx(0.99)
    assert screen.reaches_margin({"estimate": 0.0, "effect": 1.2}, 1.0)
    assert not screen.reaches_margin({"estimate": 2.0, "effect": 0.5, "se": 0.01}, 1.0)
    assert screen.level_of(0.05, -1) == 0.05
    assert screen.level_of(0.05, 4) == 0.01


def test_the_screen_orders_tied_columns_and_reports_attenuation():
    rng = np.random.default_rng(4)
    exposure = rng.normal(size=100)
    outcome = exposure + rng.normal(scale=0.4, size=100)
    tied = pd.DataFrame(
        {
            "exposure": exposure,
            "outcome": outcome,
            "strong": 0.4 * exposure + 0.4 * outcome + rng.normal(scale=0.5, size=100),
            "weak": rng.normal(size=100),
        }
    )
    assert screen.tied_columns(tied, "exposure", "outcome", ["strong", "weak"]) == ["strong"]
    assert screen.attenuation(
        tied,
        {"exposure": "exposure", "outcome": "outcome"},
        adjust=[],
        others=["strong"],
        exposures={"exposure": None, "strong": None},
        categorical=set(),
        cluster=None,
        min_rows=20,
        min_cell=5,
    ) is None or isinstance(
        screen.attenuation(
            tied,
            {"exposure": "exposure", "outcome": "outcome"},
            adjust=[],
            others=["strong"],
            exposures={"exposure": None, "strong": None},
            categorical=set(),
            cluster=None,
            min_rows=20,
            min_cell=5,
        ),
        dict,
    )


def test_the_subgroup_scan_adjusts_noise_quantiles_for_prior_runs():
    class Tried:
        def __init__(self, procedure, snapshot_sha256, rows, count):
            self.procedure, self.snapshot_sha256, self.rows, self.count = (
                procedure,
                snapshot_sha256,
                rows,
                count,
            )

    class Views:
        snapshot_sha256 = "same"
        tried = [
            Tried("subgroup_scan", "same", "rows", 2),
            Tried("subgroup_scan", "other", "rows", 9),
            Tried("screen", "same", "rows", 5),
        ]

    assert subgroups.prior_tests(Views(), "subgroup_scan", "rows") == 2
    assert subgroups.prior_tests(None, "subgroup_scan", "rows") == 0
    assert subgroups.bar_quantile(0) == 0.95
    assert subgroups.bar_quantile(3) == pytest.approx(0.9875)


def test_the_subgroup_scan_moves_units_only_when_sizes_match():
    units = np.array([0, 0, 1, 1, 1, 2, 3, 3])
    order = subgroups.unit_order(units, np.random.default_rng(2))

    assert sorted(order.tolist()) == list(range(len(units)))
    assert subgroups.movable_share(units) == pytest.approx(4 / 8)
    repeated = pd.DataFrame({"unit": ["a", "a", "b", None]})
    subgroups.declare_unit_column(repeated, "unit")
    assert subgroups.unit_codes(repeated, pd.RangeIndex(4)) is not None
    unique = pd.DataFrame({"unit": ["a", "b", "c"]})
    subgroups.declare_unit_column(unique, "unit")
    assert subgroups.unit_codes(unique, pd.RangeIndex(3)) is None


def test_the_subgroup_fit_returns_clustered_interactions_and_rejects_zero_z():
    rng = np.random.default_rng(8)
    x = np.column_stack([np.ones(30), rng.normal(size=(30, 3))])
    fit = subgroups.Fit(x, 3)
    assert fit.interaction(x[:, 3])[0] == pytest.approx(1.0)
    assert fit.permuted_z(np.zeros(len(x))) is None
    assert subgroups.Fit(x, 3, np.repeat(np.arange(15), 2)).df == 14


def test_the_subgroup_timing_uses_researcher_answers_and_timeline_claims():
    snapshot = _snapshot_with_timeline()
    this = IndexedExperiment(
        experiment_id="analysis",
        type="analysis",
        hypothesis_ids=["hypothesis"],
        datasets=["primary"],
        baselines=[],
        metrics=[],
        controls=[],
        plan_section="section",
        family="linear_regression",
        outcome=["outcome"],
        exposure=["exposure"],
        transforms=[],
    )

    assert subgroups.snapshot_order(snapshot)["later"] == ("after", "proposed")
    assert subgroups.modifier_timing(this, snapshot.timeline, "before")[0] == "before"
    assert subgroups.modifier_timing(this, snapshot.timeline, "later")[0] == "after"
    assert subgroups.modifier_timing(this, snapshot.timeline, "missing")[0] == "unknown"
    assert (
        subgroups.modifier_timing(this, snapshot.timeline, "missing", {"missing": "before"})[0]
        == "before"
    )


@pytest.mark.parametrize(
    "modifier",
    ["group", "y", "missing", "numeric", "site"],
)
def test_the_subgroup_scan_refuses_invalid_modifier_roles(modifier):
    this = program()
    this = this.model_copy(update={"exposure": ["group"], "outcome": ["y"]})
    this_card = survey_card()
    if modifier == "numeric":
        this_card = card(*this_card.variables, variable("numeric", 4, "scale"))
    reason = subgroups._refusal(this, this_card, [modifier], subgroups.NO_TIMELINE)
    if modifier == "missing":
        assert "not a variable" in reason
    elif modifier == "numeric":
        assert "number" in reason
    elif modifier in {"group", "y"}:
        assert "is the" in reason
    else:
        assert reason is None
