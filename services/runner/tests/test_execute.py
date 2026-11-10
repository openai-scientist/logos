import time

import numpy as np
import pytest
import scipy.stats as st
from logos_analysis.frame import build_analysis
from logos_analysis.registry import REGISTRY, Analysis
from logos_analysis.registry.core import Entry
from logos_contract.artifacts import AnalysisFamily, Fallback, ValueLabel
from logos_contract.jobs import DiagnosticResult, Estimate
from logos_tables.split import exploration_mask, mask_sha256

from logos_runner.execute import _negative_control, dry_run, execute
from logos_runner.firewall import check
from logos_runner.synthetic import synthesize
from tests.helpers import (
    SEED,
    TRUE_EFFECT,
    experiment,
    make_card,
    make_dry_run_request,
    make_request,
    survey,
    write_csv,
)


def run(dataset, experiments, **limits):
    path, sha256, card = dataset
    return execute(make_request(card, sha256, experiments, **limits), path)


@pytest.mark.parametrize("family", ["mean_difference", "linear_regression"])
def test_missing_codes_are_removed_so_the_true_effect_lies_in_the_interval(dataset, family):
    covariates = ["age"] if family == "linear_regression" else []
    result = run(dataset, [experiment(family=family, covariates=covariates)])
    (row,) = result.rows
    assert result.status == "done" and row.status == "computed"
    estimate = row.estimate
    assert estimate.ci_low < TRUE_EFFECT < estimate.ci_high
    assert estimate.ci_high - estimate.ci_low < 2.5  # a -99 left in would widen it past 10


def test_the_same_data_with_the_codes_left_in_gives_a_far_wider_interval(tmp_path):
    path, sha256 = write_csv(survey(), tmp_path)
    card = make_card(sha256)
    for variable in card.variables:
        variable.missing_values = []
    result = execute(make_request(card, sha256, [experiment(role="secondary")]), path)
    estimate = result.rows[0].estimate
    assert estimate.ci_high - estimate.ci_low > 5


def test_a_changed_file_makes_every_row_not_computed(dataset):
    path, sha256, card = dataset
    request = make_request(card, "0" * 64, [experiment("E1"), experiment("E2")])
    result = execute(request, path)
    assert result.status == "snapshot_changed"
    assert {r.reason for r in result.rows} == {"snapshot_changed"}
    assert [r.experiment_id for r in result.rows] == ["E1", "E2"]


def test_a_split_that_does_not_match_the_card_makes_every_row_not_computed(tmp_path):
    path, sha256 = write_csv(survey(), tmp_path)
    card = make_card(sha256)
    card.split.mask_sha256 = "f" * 64
    result = execute(make_request(card, sha256, [experiment()]), path)
    assert result.status == "not_computed"
    assert [r.reason for r in result.rows] == ["split_mismatch"]
    assert result.split_mask_sha256 is None


def test_the_result_carries_the_rebuilt_split_digest(dataset):
    result = run(dataset, [experiment()])
    assert result.split_mask_sha256 == dataset[2].split.mask_sha256


def test_one_failing_row_does_not_end_the_job(dataset):
    broken = experiment("E2", covariates=["income"])
    result = run(dataset, [broken, experiment("E1")])
    assert [(r.experiment_id, r.status) for r in result.rows] == [
        ("E2", "not_computed"),
        ("E1", "computed"),
    ]
    assert result.rows[0].reason == "missing_variable"


def test_a_library_exception_is_a_row_with_reason_error(dataset, monkeypatch):
    def boom(analysis):
        raise ZeroDivisionError

    monkeypatch.setitem(
        REGISTRY, AnalysisFamily.mean_difference, Entry(boom, lambda a: [], "symmetric")
    )
    (row,) = run(dataset, [experiment()]).rows
    assert (row.status, row.reason) == ("not_computed", "error")


def one_sample_on_the_outcome(analysis: Analysis) -> Estimate:
    """An estimator that ignores the exposure: it tests whether the outcome mean is zero."""
    outcome = analysis.frame["y"]
    test = st.ttest_1samp(outcome, 0.0)
    mean = float(outcome.mean())
    return Estimate(
        metric="mean_difference", value=mean, ci_low=mean - 1, ci_high=mean + 1,
        ci90_low=mean - 1, ci90_high=mean + 1, p_value=float(test.pvalue), n_used=len(outcome),
    )  # fmt: skip


def test_the_negative_control_flags_an_estimator_that_ignores_the_exposure(dataset, monkeypatch):
    monkeypatch.setitem(
        REGISTRY,
        AnalysisFamily.mean_difference,
        Entry(one_sample_on_the_outcome, lambda a: [], "symmetric"),
    )
    (row,) = run(dataset, [experiment()], negative_control_k=20).rows
    assert row.negative_control.k == 20
    assert row.negative_control.n_significant == 20


def test_the_negative_control_does_not_flag_the_correct_estimator(dataset):
    (row,) = run(dataset, [experiment()], negative_control_k=20).rows
    assert row.negative_control.k == 20
    assert row.negative_control.n_significant <= 4


def test_only_primary_rows_get_a_control_and_variants(dataset):
    (row,) = run(dataset, [experiment(role="secondary")]).rows
    assert row.negative_control is None and row.variants == []
    (row,) = run(dataset, [experiment()], negative_control_k=0).rows
    assert row.negative_control is None


def test_a_primary_row_gets_the_sensitivity_variants(dataset):
    (row,) = run(dataset, [experiment(family="linear_regression", covariates=["age"])]).rows
    variants = {v.variant: v for v in row.variants}
    assert set(variants) == {"no_covariates", "winsorized"}
    assert all(v.status == "computed" for v in variants.values())
    (row,) = run(dataset, [experiment()]).rows
    assert {v.variant for v in row.variants} == {"winsorized", "rank_family"}
    ranked = next(v for v in row.variants if v.variant == "rank_family")
    assert ranked.estimate.metric == "a12_minus_half"


def test_a_bad_diagnostic_switches_to_the_declared_fallback(dataset, monkeypatch):
    real = REGISTRY[AnalysisFamily.mean_difference]
    bad = DiagnosticResult(check="not_converged", bad=True)
    monkeypatch.setitem(
        REGISTRY, AnalysisFamily.mean_difference, Entry(real.estimate, lambda a: [bad], "symmetric")
    )
    fallback = Fallback(when="not_converged", use=AnalysisFamily.rank_difference)
    (row,) = run(dataset, [experiment(fallbacks=[fallback])]).rows
    assert row.family == AnalysisFamily.rank_difference
    assert row.fallback == "not_converged"
    assert row.estimate.metric == "a12_minus_half"


def test_a_good_diagnostic_keeps_the_family(dataset):
    fallback = Fallback(when="not_converged", use=AnalysisFamily.rank_difference)
    (row,) = run(dataset, [experiment(fallbacks=[fallback])]).rows
    assert row.family == AnalysisFamily.mean_difference and row.fallback is None


def test_rows_that_are_not_analyses_are_left_out(dataset):
    benchmark = experiment("B1", type="base", family=None)
    result = run(dataset, [benchmark, experiment("E1")])
    assert [r.experiment_id for r in result.rows] == ["E1"]


def two_row_group_dataset(tmp_path):
    """The survey where only two rows (one liked, one not) are in group b."""
    frame = survey()
    valid = frame.index[~frame["y"].isin(["-99", "-99.0"])]
    frame["group"] = "a"
    frame.loc[[valid[0], valid[1]], "group"] = "b"
    frame.loc[[valid[0], valid[1]], "liked"] = ["yes", "no"]
    path, sha256 = write_csv(frame, tmp_path)
    return path, sha256, make_card(sha256)


@pytest.mark.parametrize(
    ("family", "extra", "smallest"),
    [
        ("mean_difference", {}, 2),
        ("logistic_regression", {"outcome": ["liked"], "event_level": "yes"}, 1),
    ],
)
def test_a_two_row_group_sets_min_cell_and_the_firewall_withholds_the_row(
    tmp_path, family, extra, smallest
):
    path, sha256, card = two_row_group_dataset(tmp_path)
    request = make_request(card, sha256, [experiment(family=family, rows="all", **extra)])
    (row,) = execute(request, path).rows
    assert row.status == "computed" and row.estimate.min_cell == smallest
    (checked,) = check(execute(request, path), request).rows
    assert (checked.status, checked.reason) == ("not_computed", "disclosure")
    assert checked.estimate is None


def test_a_negative_control_cut_short_by_the_deadline_is_not_reported(dataset, monkeypatch):
    path, sha256, card = dataset
    request = make_request(card, sha256, [experiment()], negative_control_k=50)
    analysis = build_analysis(survey(), card, experiment(), np.ones(len(survey()), dtype=bool), 1)

    def slow(analysis: Analysis) -> Estimate:
        time.sleep(0.02)
        return one_sample_on_the_outcome(analysis)

    monkeypatch.setitem(
        REGISTRY, AnalysisFamily.mean_difference, Entry(slow, lambda a: [], "symmetric")
    )
    family = AnalysisFamily.mean_difference
    cut = _negative_control(analysis, family, 0, request, time.monotonic() + 0.1)
    full = _negative_control(analysis, family, 0, request, time.monotonic() + 600)
    assert cut is None
    assert full is not None and full.k == 50


# -- dry run ------------------------------------------------------------------------------------


def dry(experiments, **limits):
    return dry_run(make_dry_run_request(make_card("0" * 64), experiments, **limits))


def test_a_dry_run_computes_a_valid_row_on_the_synthetic_copy():
    result = dry([experiment()])
    (row,) = result.rows
    assert result.status == "done" and row.status == "computed"
    assert row.estimate is not None


def test_a_dry_run_row_naming_an_absent_variable_is_missing_variable():
    result = dry([experiment("E1", outcome=["absent"]), experiment("E2")])
    assert [(r.experiment_id, r.status, r.reason) for r in result.rows] == [
        ("E1", "not_computed", "missing_variable"),
        ("E2", "computed", None),
    ]


def test_a_dry_run_runs_no_negative_control_and_no_variant():
    (row,) = dry([experiment(covariates=["age"])], negative_control_k=20).rows
    assert row.status == "computed"
    assert row.negative_control is None and row.variants == []


def test_a_dry_run_uses_the_request_seed(monkeypatch):
    seen = []
    real = synthesize

    def spy(card, seed):
        seen.append(seed)
        return real(card, seed)

    monkeypatch.setattr("logos_runner.execute.synthesize", spy)
    dry([experiment()])
    assert seen == [SEED]


def rare_level_card():
    card = make_card("0" * 64, n_rows=3000)
    card.variables[0].values = [
        ValueLabel(value="a", count=1500),
        ValueLabel(value="b", count=1500),
    ]
    card.variables[3].values = [
        ValueLabel(value="no", count=2992),
        ValueLabel(value="yes", count=8),
    ]
    return card


def test_a_declared_fallback_fires_on_a_synthetic_copy_built_to_trigger_it():
    fallback = Fallback(when="expected_cell_below_5", use=AnalysisFamily.fisher_exact)
    row = experiment(
        family="chi_square", outcome=["liked"], exposure=["group"], reference_level=None,
        fallbacks=[fallback],
    )  # fmt: skip
    (out,) = dry_run(make_dry_run_request(rare_level_card(), [row])).rows
    assert out.fallback == "expected_cell_below_5"
    assert out.family == AnalysisFamily.fisher_exact


def test_a_dry_run_on_a_card_without_a_split_is_split_mismatch():
    card = make_card("0" * 64)
    card.split = None
    result = dry_run(make_dry_run_request(card, [experiment()]))
    assert result.status == "not_computed"
    assert [r.reason for r in result.rows] == ["split_mismatch"]


def test_a_card_split_by_unit_is_rebuilt_from_the_unit_column_of_the_file(tmp_path):
    frame = survey().assign(school=np.arange(len(survey())) // 4)
    path, sha256 = write_csv(frame, tmp_path)
    card = make_card(sha256)
    split = card.split.model_copy(update={"method": "by_unit", "unit_column": "school"})
    mask = exploration_mask(len(frame), split, frame["school"])
    card.split = split.model_copy(
        update={
            "n_exploration": int(mask.sum()),
            "n_confirmation": int((~mask).sum()),
            "mask_sha256": mask_sha256(mask),
        }
    )
    assert card.split.mask_sha256 != make_card(sha256).split.mask_sha256
    result = execute(make_request(card, sha256, [experiment()]), path)
    assert result.status == "done" and result.split_mask_sha256 == card.split.mask_sha256
    # Positive control: the same card over a file without the unit column cannot be rebuilt.
    (tmp_path / "bare").mkdir()
    bare, bare_sha = write_csv(survey(), tmp_path / "bare")
    card.source = card.source.model_copy(update={"sha256": bare_sha})
    missing = execute(make_request(card, bare_sha, [experiment()]), bare)
    assert missing.status == "not_computed"
    assert [r.reason for r in missing.rows] == ["split_mismatch"]
