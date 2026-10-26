"""The data role "analysis": its pack and the validators over a data card."""

import pytest
from logos_contract.artifacts import SURVEY_FAMILIES, DataCard, Split

from logos_experiment_design.contracts import Profile
from logos_experiment_design.packs import load_pack
from logos_experiment_design.packs.validators import (
    VALIDATORS,
    causal_adjustment,
    run,
    smallest_effect,
    survey_design,
)
from logos_experiment_design.publication.experiment_index import ExperimentIndex, IndexedExperiment
from tests.support.data_card import card_body, make_card

NAMES = [
    "variables_exist",
    "measure_fit",
    "levels_named",
    "signed_effect",
    "one_primary",
    "missing_plan",
    "split_discipline",
    "small_cells",
    "resampling_seed",
    "smallest_effect",
    "causal_adjustment",
    "survey_design",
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
        role="primary",
        family="mean_difference",
        rows="confirmation",
        plan_section="## Analysis A1: H1",
    )
    return IndexedExperiment(**(values | changes))


# no variable of the clean analysis has missing values
CLEAN = dict(
    outcome=["rank"],
    exposure=["group"],
    covariates=[],
    family="rank_difference",
    reference_level="office",
)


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
    index, resources = scenario(**CLEAN)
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
    "outcome,family,fits",
    [
        ("satisfaction", "mean_difference", True),
        ("satisfaction", "chi_square", False),
        ("satisfaction", "pearson", True),
        ("rank", "pearson", False),
        ("rank", "rank_difference", True),
        ("rank", "ordinal_regression", True),
        ("rank", "linear_regression", False),
        ("group", "logistic_regression", True),
        ("group", "fisher_exact", True),
        ("region", "logistic_regression", False),
        ("region", "multinomial_regression", True),
        ("region", "chi_square", True),
        ("region", "mean_difference", False),
    ],
)
def test_measure_fit_follows_the_outcome_measurement_level(outcome, family, fits):
    index, resources = scenario(outcome=[outcome], family=family)
    findings = VALIDATORS["measure_fit"](index, resources)
    if fits:
        assert findings == []
    else:
        (finding,) = findings
        assert finding.severity == "MAJOR" and finding.category == "measurement_level"
        assert outcome in finding.issue and family in finding.issue


def test_measure_fit_skips_an_outcome_recoded_before_the_analysis():
    binarize = {"kind": "binarize", "variables": ["satisfaction"], "levels": ["4", "5"]}
    index, resources = scenario(family="logistic_regression", transforms=[binarize])
    assert VALIDATORS["measure_fit"](index, resources) == []


def test_an_analysis_without_a_family_is_a_major_finding():
    index, resources = scenario(family=None)
    (finding,) = VALIDATORS["measure_fit"](index, resources)
    assert finding.severity == "MAJOR" and "family" in finding.issue


AGENT = dict(family=None, method="A mixed trajectory model", metric="slope", outcome=["ghost"])


def test_an_agent_row_with_method_and_metric_has_no_finding():
    index, resources = scenario(**AGENT)
    assert VALIDATORS["measure_fit"](index, resources) == []
    assert VALIDATORS["signed_effect"](index, resources) == []
    assert VALIDATORS["smallest_effect"](index, resources) == []


def test_an_agent_row_without_a_metric_is_major():
    index, resources = scenario(**AGENT | {"metric": None})
    (finding,) = VALIDATORS["measure_fit"](index, resources)
    assert finding.severity == "MAJOR" and "metric" in finding.issue


def test_an_agent_row_needs_a_role():
    index, resources = scenario(**AGENT | {"role": None})
    (finding,) = VALIDATORS["measure_fit"](index, resources)
    assert finding.severity == "MAJOR" and "role" in finding.issue


def test_an_agent_row_is_major_when_a_registry_family_fits():
    index, resources = scenario(**AGENT | {"outcome": ["satisfaction"]})
    (finding,) = VALIDATORS["measure_fit"](index, resources)
    assert finding.severity == "MAJOR" and "mean_difference" in finding.issue


def test_an_agent_row_under_a_survey_design_is_major():
    index, resources = survey_scenario(**AGENT)
    (finding,) = survey_design(index, resources)
    assert finding.severity == "MAJOR" and "design-based" in finding.issue


def test_the_analysis_prompt_states_the_agent_row_rules():
    from logos_experiment_design.agents.prompts import _ANALYSIS_INDEXER, _ANALYSIS_RULES

    assert "set method" in _ANALYSIS_INDEXER and "metric" in _ANALYSIS_INDEXER
    assert "stated in words" in _ANALYSIS_RULES and "survey design" in _ANALYSIS_RULES


def levels(**changes):
    index, resources = scenario(**changes)
    return VALIDATORS["levels_named"](index, resources)


def test_levels_named_requires_a_reference_level_for_a_two_level_exposure():
    (finding,) = levels(exposure=["group"])
    assert finding.severity == "MAJOR" and finding.category == "measurement_level"
    assert "reference_level" in finding.issue and "group" in finding.issue
    assert levels(exposure=["group"], reference_level="remote") == []


def test_levels_named_ignores_exposures_that_need_no_reference():
    assert levels(exposure=["region"]) == []  # three levels
    assert levels(exposure=["satisfaction"], family="pearson", outcome=["rank"]) == []  # scale
    assert levels(role="secondary") == []
    recode = {"kind": "binarize", "variables": ["group"], "levels": ["remote"]}
    assert levels(transforms=[recode]) == []
    # an effect size without a sign has no level to measure it against
    assert levels(exposure=["group"], family="chi_square", outcome=["region"]) == []


def test_levels_named_requires_an_event_level_for_an_event_family():
    base = dict(outcome=["group"], exposure=["satisfaction"], reference_level=None)
    (finding,) = levels(family="logistic_regression", **base)
    assert finding.severity == "MAJOR" and "event_level" in finding.issue
    assert levels(family="logistic_regression", event_level="remote", **base) == []
    assert levels(family="chi_square", **base) == []


def test_levels_named_rejects_a_level_the_card_does_not_list():
    (finding,) = levels(reference_level="Remote")
    assert finding.severity == "MAJOR" and "'Remote'" in finding.issue
    (finding,) = levels(
        family="logistic_regression",
        outcome=["group"],
        exposure=["satisfaction"],
        event_level="home",
    )
    assert "'home'" in finding.issue and "office, remote" in finding.issue


def signed(prediction="> 0", **changes):
    index, resources = scenario(**changes)
    resources["hypotheses"] = [{"id": "H1", "prediction": prediction}]
    return VALIDATORS["signed_effect"](index, resources)


@pytest.mark.parametrize("family", ["anova", "kruskal", "chi_square", "multinomial_regression"])
@pytest.mark.parametrize("prediction", ["> 0", "< 0"])
def test_signed_effect_rejects_an_unsigned_family_for_a_directional_prediction(family, prediction):
    (finding,) = signed(prediction, family=family)
    assert finding.severity == "MAJOR" and finding.category == "measurement_level"
    assert family in finding.issue and "!= 0" in finding.suggestion


def test_signed_effect_allows_what_needs_no_sign():
    assert signed(family="mean_difference") == []
    assert signed("!= 0", family="anova") == []
    assert signed("≈ 0", family="chi_square") == []
    assert signed(family="anova", role="secondary") == []
    assert VALIDATORS["signed_effect"](*scenario(family="anova")) == []  # no hypotheses given


def test_signed_effect_requires_two_paired_outcomes_for_mcnemar():
    (finding,) = signed("!= 0", family="mcnemar", outcome=["group"])
    assert finding.severity == "MAJOR" and "McNemar" in finding.issue
    assert signed("!= 0", family="mcnemar", outcome=["group", "region"]) == []


def test_the_analysis_prompt_states_the_sign_and_mcnemar_rules():
    from logos_experiment_design.agents.prompts import prompt

    text = prompt("indexer", analysis=True)
    assert "signed effect" in text and "!= 0" in text
    assert "first the earlier measure" in text and "more events in the second" in text
    assert "mcnemar" not in prompt("indexer").lower()


def test_two_primaries_for_one_hypothesis_is_major():
    first = experiment()
    second = experiment(experiment_id="A2", plan_section="## Analysis A2: H1")
    index = ExperimentIndex(plan_sha256="0" * 64, experiments=[first, second])
    (finding,) = VALIDATORS["one_primary"](index, {"hypothesis_ids": ["H1"]})
    assert finding.severity == "MAJOR" and "H1" in finding.issue and "2" in finding.issue


def test_a_hypothesis_without_a_primary_is_major_and_one_primary_each_is_clean():
    index, _ = scenario(role="secondary")
    (finding,) = VALIDATORS["one_primary"](index, {"hypothesis_ids": ["H1"]})
    assert finding.severity == "MAJOR" and "0 primary" in finding.issue
    # a hypothesis that no analysis row names has no primary either
    index, _ = scenario()
    (finding,) = VALIDATORS["one_primary"](index, {"hypothesis_ids": ["H1", "H2"]})
    assert "H2" in finding.issue
    other = experiment(experiment_id="A2", hypothesis_ids=["H2"], plan_section="## Analysis A2")
    both = ExperimentIndex(plan_sha256="0" * 64, experiments=[experiment(), other])
    assert VALIDATORS["one_primary"](both, {"hypothesis_ids": ["H1", "H2"]}) == []
    assert VALIDATORS["one_primary"](both, {}) == []


def test_missing_plan_notes_that_complete_case_analysis_drops_rows():
    index, resources = scenario()
    (finding,) = VALIDATORS["missing_plan"](index, resources)
    assert finding.severity == "MINOR" and finding.category == "missing_data"
    assert "satisfaction" in finding.issue and "complete cases" in finding.issue
    # no used variable has missing values: nothing to note
    index, resources = scenario(outcome=["rank"], exposure=["group"], covariates=[])
    assert VALIDATORS["missing_plan"](index, resources) == []


def test_split_discipline_requires_the_confirmation_rows_when_a_split_exists():
    index, resources = scenario(rows="all")
    (finding,) = VALIDATORS["split_discipline"](index, resources)
    assert finding.severity == "MAJOR" and finding.category == "split_discipline"
    assert finding.due == "now"
    index, resources = scenario(rows=None)
    assert len(VALIDATORS["split_discipline"](index, resources)) == 1
    index, resources = scenario(rows="exploration", role="exploratory")
    (finding,) = VALIDATORS["split_discipline"](index, resources)
    assert finding.severity == "MINOR"
    index, resources = scenario(rows="all", card=make_card(split=None))
    assert VALIDATORS["split_discipline"](index, resources) == []


def test_primary_on_exploration_rows_is_major():
    index, resources = scenario(**CLEAN | dict(rows="exploration"))
    (finding,) = run(load_pack(None, role="analysis"), index, resources)
    assert finding.severity == "MAJOR" and finding.category == "split_discipline"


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
    """The plan allows exploration rows for the MDE assumptions."""
    card = make_card()
    plain = dict(rows="exploration")
    for name in ("missing_plan", "split_discipline"):
        index, resources = scenario(card=card, experiment_id="H1-MDE", **plain)
        found = VALIDATORS[name](index, resources)
        index, resources = scenario(
            card=card,
            experiment_id="H1-MDE",
            plan_section="## Precision and detectable effects",
            metrics=["approximate mean-difference MDE calculation"],
            **plain,
        )
        assert VALIDATORS[name](index, resources) == []
        assert all("H1-MDE" in f.issue for f in found)


def test_resampling_experiment_without_a_seed_is_flagged():
    """No analysis validator asked a seed for bootstrap or simulation."""
    for metric in ("percentile bootstrap", "permutation test", "simulation of power", "resampling"):
        index, resources = scenario(**CLEAN | dict(metrics=[metric], seeds=None))
        (finding,) = run(load_pack(None, role="analysis"), index, resources)
        assert finding.category == "reproducibility" and "A1" in finding.issue
    index, resources = scenario(**CLEAN | dict(metrics=["percentile bootstrap"], seeds=20250301))
    assert run(load_pack(None, role="analysis"), index, resources) == []


# -- smallest effect of interest and causal adjustment

HYPOTHESES = [
    {"id": "H1", "prediction": "> 0", "claim_type": "association", "confounders": []},
]
SESOI_PLAN = "# Plan\n\nThe smallest effect of interest is 0.3 points, the least that matters.\n"


def with_hypotheses(plan="", card=None, hypotheses=HYPOTHESES, **changes):
    index, resources = scenario(plan, card, **changes)
    return index, resources | {"hypotheses": hypotheses}


def sized_card(n_each: int, sd: float):
    """A card whose two exposure levels each hold ``n_each`` rows and no split."""
    body = card_body()
    body["n_rows"] = 2 * n_each
    body["split"] = None
    for variable in body["variables"]:
        if variable["name"] == "satisfaction":
            variable["summary"] = {"n_valid": 2 * n_each, "n_missing": 0, "sd": sd}
        if variable["name"] == "group":
            variable["values"] = [
                {"value": "office", "count": n_each},
                {"value": "remote", "count": n_each},
            ]
    return DataCard.model_validate(body)


def test_primary_without_sesoi_is_minor():
    index, resources = with_hypotheses(**CLEAN)
    (finding,) = smallest_effect(index, resources)
    assert (finding.severity, finding.category) == ("MINOR", "effect_size")


def test_a_prediction_of_no_effect_needs_no_sesoi():
    hypotheses = [{"id": "H1", "prediction": "≈ 0"}]
    index, resources = with_hypotheses(hypotheses=hypotheses, **CLEAN)
    assert smallest_effect(index, resources) == []


def test_sesoi_not_in_plan_text_is_major():
    # the number is only inside the specification table
    plan = "# Plan\n\n## Analysis specification\n\n| A1 | 0.3 (policy) |\n"
    index, resources = with_hypotheses(plan, sesoi=0.3, sesoi_source="policy", **CLEAN)
    (finding,) = smallest_effect(index, resources)
    assert (finding.severity, finding.category) == ("MAJOR", "effect_size")


def test_a_sesoi_found_only_inside_a_hypothesis_id_is_not_in_the_plan_text():
    plan = "# Plan\n\n## Analysis A1: H1\n\nThe smallest effect of interest is stated later.\n"
    index, resources = with_hypotheses(plan, sesoi=1, sesoi_source="policy", **CLEAN)
    (finding,) = smallest_effect(index, resources)
    assert (finding.severity, finding.category) == ("MAJOR", "effect_size")


def test_sesoi_without_a_source_is_major():
    index, resources = with_hypotheses(SESOI_PLAN, sesoi=0.3, sesoi_source=" ", **CLEAN)
    (finding,) = smallest_effect(index, resources)
    assert finding.severity == "MAJOR" and finding.id.startswith("sesoi-source")


def test_a_sourced_sesoi_in_the_plan_text_has_no_finding():
    index, resources = with_hypotheses(SESOI_PLAN, sesoi=0.3, sesoi_source="policy", **CLEAN)
    assert smallest_effect(index, resources) == []


def mean_scenario(card, sesoi):
    return with_hypotheses(
        f"# Plan\n\nSESOI {sesoi:g} points, from the pilot.\n",
        card,
        sesoi=sesoi,
        sesoi_source="pilot",
        outcome=["satisfaction"],
        exposure=["group"],
        covariates=[],
    )


def test_undetectable_sesoi_is_major():
    index, resources = mean_scenario(sized_card(50, 1.0), 0.1)
    (finding,) = smallest_effect(index, resources)
    assert (finding.severity, finding.category) == ("MAJOR", "effect_size")
    assert "0.100" in finding.issue and "0.566" in finding.issue  # both numbers, 3 places


def test_detectable_sesoi_has_no_finding():
    index, resources = mean_scenario(sized_card(2000, 1.0), 0.3)
    assert smallest_effect(index, resources) == []


def test_mde_uses_the_confirmation_share_of_each_level():
    card = sized_card(2000, 1.0)
    card.split = Split(seed=1, exploration_fraction=0.99, n_exploration=3960, n_confirmation=40)
    index, resources = mean_scenario(card, 0.3)
    (finding,) = smallest_effect(index, resources)
    assert finding.id.startswith("sesoi-power")


def test_correlation_sesoi_uses_r():
    kwargs = dict(family="pearson", outcome=["satisfaction"], exposure=["rank"], covariates=[])
    plan = "# Plan\n\nSESOI r = 0.1, a small correlation by convention.\n"
    small = sized_card(50, 1.0)  # 100 rows: the smallest detectable |r| is about 0.28
    index, resources = with_hypotheses(plan, small, sesoi=0.1, sesoi_source="convention", **kwargs)
    (finding,) = smallest_effect(index, resources)
    assert finding.id.startswith("sesoi-power") and "0.100" in finding.issue
    big = sized_card(2000, 1.0)  # 4000 rows: about 0.044
    index, resources = with_hypotheses(plan, big, sesoi=0.1, sesoi_source="convention", **kwargs)
    assert smallest_effect(index, resources) == []


def test_level_below_min_cell_skips_mde():
    card = sized_card(50, 1.0)
    card.variable("group").values[1].count = None
    index, resources = mean_scenario(card, 0.1)
    assert smallest_effect(index, resources) == []


def test_other_families_and_rows_skip_mde():
    card = sized_card(50, 1.0)
    index, resources = mean_scenario(card, 0.1)
    index.experiments[0].family = "rank_difference"
    assert smallest_effect(index, resources) == []
    index, resources = mean_scenario(card, 0.1)
    index.experiments[0].rows = "all"
    assert smallest_effect(index, resources) == []


def test_causal_primary_missing_confounder_is_major():
    hypotheses = [
        {"id": "H1", "prediction": "> 0", "claim_type": "causal", "confounders": ["rank", "age"]}
    ]
    index, resources = with_hypotheses(hypotheses=hypotheses, **CLEAN)
    (finding,) = causal_adjustment(index, resources)
    assert (finding.severity, finding.category) == ("MAJOR", "confounding")
    assert "rank" in finding.issue and "age" not in finding.issue  # age is not a card variable
    index, resources = with_hypotheses(hypotheses=hypotheses, **(CLEAN | {"covariates": ["rank"]}))
    assert causal_adjustment(index, resources) == []


def test_a_confounder_adjusted_through_a_derived_variable_counts():
    hypotheses = [
        {"id": "H1", "prediction": "> 0", "claim_type": "causal", "confounders": ["rank"]}
    ]
    zscore = {"kind": "zscore", "variables": ["rank"], "into": "rank_z"}
    changes = CLEAN | {"covariates": ["rank_z"], "transforms": [zscore]}
    index, resources = with_hypotheses(hypotheses=hypotheses, **changes)
    assert causal_adjustment(index, resources) == []


def test_an_association_claim_needs_no_adjustment():
    index, resources = with_hypotheses(**CLEAN)
    assert causal_adjustment(index, resources) == []


def test_old_run_without_hypotheses_file_finds_nothing_new():
    index, resources = scenario(**CLEAN)
    assert smallest_effect(index, resources) == []
    assert causal_adjustment(index, resources) == []


def survey_scenario(design=True, **changes):
    card = make_card(design={"weight": "satisfaction"}) if design else make_card()
    index = ExperimentIndex(plan_sha256="0" * 64, experiments=[experiment(**changes)])
    return index, {"data_card": card}


def test_survey_design_finds_nothing_without_a_card_design():
    index, resources = survey_scenario(design=False, family="anova")
    assert survey_design(index, resources) == []


def test_survey_design_rejects_a_family_without_a_design_based_estimator():
    index, resources = survey_scenario(family="anova")
    (finding,) = survey_design(index, resources)
    assert (finding.severity, finding.category) == ("MAJOR", "statistics")
    assert finding.anchor == "Analysis A1: H1" and "anova" in finding.issue


def test_survey_design_rejects_a_fallback_outside_the_list():
    fallback = {"when": "not_converged", "use": "rank_difference"}
    index, resources = survey_scenario(family="linear_regression", fallbacks=[fallback])
    (finding,) = survey_design(index, resources)
    assert "rank_difference" in finding.issue and "linear_regression" not in finding.issue


def test_survey_design_accepts_the_listed_families():
    for family in SURVEY_FAMILIES:
        index, resources = survey_scenario(family=family.value)
        assert survey_design(index, resources) == []


def test_the_design_prompt_names_exactly_the_survey_families():
    text = load_pack(None, role="analysis").role_addenda["design"]
    names = ", ".join(sorted(f.value for f in SURVEY_FAMILIES))
    assert "{" not in text and f"uses one of: {names};" in text
    assert len(SURVEY_FAMILIES) == 4
