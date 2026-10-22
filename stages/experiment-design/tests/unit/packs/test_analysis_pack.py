"""The data role "analysis": its pack and the five validators over a data card."""

import pytest

from logos_experiment_design.contracts import Profile
from logos_experiment_design.packs import load_pack
from logos_experiment_design.packs.validators import VALIDATORS, run
from logos_experiment_design.publication.experiment_index import ExperimentIndex, IndexedExperiment
from tests.support.data_card import make_card

NAMES = [
    "variables_exist",
    "measure_fit",
    "missing_plan",
    "split_discipline",
    "small_cells",
    "resampling_seed",
]


def experiment(**changes) -> IndexedExperiment:
    values = dict(
        experiment_id="A1",
        type="analysis",
        hypothesis_ids=["H1"],
        datasets=["D1"],
        baselines=[],
        metrics=[],
        controls=[],
        outcome=["satisfaction"],
        exposure=["group"],
        covariates=["rank"],
        test="Welch t-test",
        missing_data="Listwise deletion; sensitivity analysis with multiple imputation.",
        rows="confirmation",
        plan_section="## Analysis A1: H1",
    )
    return IndexedExperiment(**(values | changes))


def scenario(plan="", card=None, **changes):
    index = ExperimentIndex(plan_sha256="0" * 64, experiments=[experiment(**changes)])
    return index, {"data_card": card or make_card(), "plan": plan}


def test_pack_composition_is_base_plus_analysis():
    pack = load_pack(Profile(domain="ml", research_type="ablation"), role="analysis")
    assert pack.layers == ("base", "analysis") and pack.notes == ()
    assert (pack.min_benchmarks, pack.min_baselines) == (0, 0)
    assert list(pack.validators) == NAMES
    assert pack.calculators == {
        "independent_pooled_t",
        "cluster_equal_size_t",
        "mde_two_groups",
        "correlation_mde",
        "holm",
        "bootstrap_ci",
    }
    assert pack.registry == ()
    assert pack.template.startswith("# Statistical analysis plan")
    assert "data_card.md" in pack.role_addenda["design"]
    assert {
        "variable_validity",
        "measurement_level",
        "missing_data",
        "confounding",
        "multiplicity",
        "split_discipline",
        "effect_size",
        "small_cells",
        "selective_reporting",
    } == {item.category for item in pack.rubric}


def test_every_validator_is_registered():
    assert set(NAMES) <= VALIDATORS.keys()


def test_a_clean_analysis_has_no_findings():
    index, resources = scenario()
    assert run(load_pack(None, role="analysis"), index, resources) == []


def test_validators_find_nothing_without_a_data_card():
    index, _ = scenario(outcome=["nope"], rows="all")
    assert all(VALIDATORS[name](index, {}) == [] for name in NAMES)


def test_variables_exist_rejects_an_unknown_name_and_a_missing_role():
    index, resources = scenario(covariates=["nope"])
    (finding,) = VALIDATORS["variables_exist"](index, resources)
    assert finding.severity == "MAJOR" and finding.category == "variable_validity"
    assert "nope" in finding.issue and finding.anchor == "Analysis A1: H1"
    index, resources = scenario(exposure=[])
    (finding,) = VALIDATORS["variables_exist"](index, resources)
    assert finding.severity == "MAJOR" and "no exposure" in finding.issue


@pytest.mark.parametrize(
    "outcome,test,fits",
    [
        ("satisfaction", "Welch t-test of the group difference", True),
        ("satisfaction", "chi-square test of independence", False),
        ("satisfaction", "Pearson correlation", True),
        ("satisfaction", "Pearson correlation with a Fisher z interval", True),
        ("rank", "Pearson correlation", False),
        ("rank", "Mann-Whitney U test", True),
        ("rank", "Ordinal logistic regression", True),
        ("rank", "Linear regression on the rank codes", False),
        ("group", "Logistic regression", True),
        ("group", "Fisher's exact test", True),
        ("region", "Logistic regression", False),
        ("region", "Multinomial logistic regression", True),
        ("region", "chi-square test", True),
        ("region", "A descriptive cross-tabulation", True),
    ],
)
def test_measure_fit_follows_the_outcome_measurement_level(outcome, test, fits):
    index, resources = scenario(outcome=[outcome], test=test)
    findings = VALIDATORS["measure_fit"](index, resources)
    if fits:
        assert findings == []
    else:
        (finding,) = findings
        assert finding.severity == "MINOR" and finding.category == "measurement_level"
        assert outcome in finding.issue


def test_missing_plan_asks_for_handling_of_variables_with_missing_values():
    index, resources = scenario(missing_data=None)
    (finding,) = VALIDATORS["missing_plan"](index, resources)
    assert finding.severity == "MINOR" and finding.category == "missing_data"
    assert "satisfaction" in finding.issue
    # no used variable has missing values: nothing to plan
    index, resources = scenario(
        outcome=["rank"], exposure=["group"], covariates=[], missing_data=None
    )
    assert VALIDATORS["missing_plan"](index, resources) == []


def test_split_discipline_requires_the_confirmation_rows_when_a_split_exists():
    index, resources = scenario(rows="all")
    (finding,) = VALIDATORS["split_discipline"](index, resources)
    assert finding.severity == "MINOR" and finding.category == "split_discipline"
    assert finding.due == "now"
    index, resources = scenario(rows=None)
    assert len(VALIDATORS["split_discipline"](index, resources)) == 1
    index, resources = scenario(rows="all", card=make_card(split=None))
    assert VALIDATORS["split_discipline"](index, resources) == []


def test_small_cells_wants_a_merge_or_exclude_rule_near_the_exposure():
    index, resources = scenario(exposure=["contract"], plan="Compare by contract type.")
    (finding,) = VALIDATORS["small_cells"](index, resources)
    assert finding.severity == "MINOR" and finding.category == "small_cells"
    assert "contract" in finding.issue
    plan = "The casual level of contract has too few rows, so it is merged into fixed."
    index, resources = scenario(exposure=["contract"], plan=plan)
    assert VALIDATORS["small_cells"](index, resources) == []
    far = "We exclude nothing here." + " " * 600 + "Compare by contract type."
    index, resources = scenario(exposure=["contract"], plan=far)
    assert len(VALIDATORS["small_cells"](index, resources)) == 1
    # a scale or well-filled exposure is not a small-cell case
    index, resources = scenario(exposure=["group"], plan="")
    assert VALIDATORS["small_cells"](index, resources) == []


def test_precision_experiment_on_exploration_rows_is_not_flagged_and_findings_name_the_experiment():
    """Audit of live6: the plan allows exploration rows for the MDE assumptions."""
    card = make_card()
    plain = dict(rows="exploration", missing_data="")
    for name in ("missing_plan", "split_discipline"):
        index, resources = scenario(card=card, experiment_id="H1-MDE", **plain)
        found = VALIDATORS[name](index, resources)
        index, resources = scenario(
            card=card,
            experiment_id="H1-MDE",
            plan_section="## Precision and detectable effects",
            test="approximate mean-difference MDE calculation",
            **plain,
        )
        assert VALIDATORS[name](index, resources) == []
        assert all("H1-MDE" in f.issue for f in found)


def test_resampling_experiment_without_a_seed_is_flagged():
    """Audit of live6: no analysis validator asked a seed for bootstrap or simulation."""
    for test in ("percentile bootstrap", "permutation test", "simulation of power", "resampling"):
        index, resources = scenario(test=test, seeds=None)
        (finding,) = run(load_pack(None, role="analysis"), index, resources)
        assert finding.category == "reproducibility" and "A1" in finding.issue
    index, resources = scenario(test="percentile bootstrap", seeds=20250301)
    assert run(load_pack(None, role="analysis"), index, resources) == []
