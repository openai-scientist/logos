from logos_design import comparisons
from logos_design.comparisons import TESTS, misfit

KINDS = ("predict", "compare_methods", "ablation", "forecast", "compare_groups", "describe",
         "cluster", "explore")  # fmt: skip


def test_the_test_written_for_a_design_always_fits_it():
    for kind in KINDS:
        for sealed in (False, True):
            test = comparisons.test_for(kind, sealed)
            assert test in TESTS and misfit(test, kind, sealed) is None


def test_a_test_that_ignores_shared_training_rows_does_not_fit_folds():
    why = misfit("paired_t", "predict", False)
    assert why is not None and "corrected_resampled_t" in why
    assert misfit("paired_bootstrap_on_sealed", "predict", False) is not None
