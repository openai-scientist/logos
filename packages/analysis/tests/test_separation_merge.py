"""A fit that separates on a rare level of a categorical covariate is fitted again by the same
family after the level is merged, only when the plan registers the branch.

The logistic regression of independent rows no longer separates on such a level: it leaves the
level's rows out (``informative_rows``). The design-based fit of a survey keeps every row, so the
branch is tested on rows that carry a survey design."""

from logos_contract.artifacts import AnalysisFamily

from logos_analysis.registry.contract import version_of


def test_the_version_of_the_regression_families_records_the_changed_method():
    assert version_of(AnalysisFamily.linear_regression) == 3
    assert version_of(AnalysisFamily.logistic_regression) == 5
