import pytest
from logos_contract import JobResult
from logos_contract.jobs import Estimate, RowResult, VariantResult

from logos_runner import __version__
from logos_runner.firewall import FirewallError, check
from tests.helpers import experiment, make_card, make_request


@pytest.fixture
def request_():
    return make_request(make_card("0" * 64, min_cell=5), "0" * 64, [experiment("E1")])


def estimate(**changes) -> Estimate:
    fields = dict(
        metric="mean_difference", value=1.0, ci_low=0.5, ci_high=1.5, ci90_low=0.6, ci90_high=1.4,
        p_value=0.01, n_used=100, residual_df=50,
    )  # fmt: skip
    return Estimate(**(fields | changes))


def result(row: RowResult | None = None, **changes) -> JobResult:
    row = row or RowResult(
        experiment_id="E1", status="computed", family="mean_difference", estimate=estimate()
    )
    fields = dict(status="done", rows=[row], runner_version=__version__)
    return JobResult(**(fields | changes))


def test_a_clean_result_passes_unchanged(request_):
    assert check(result(), request_) == result()


@pytest.mark.parametrize(
    "small",
    [{"n_used": 4}, {"min_cell": 4}, {"residual_df": 9}],
    ids=["rows", "table cell", "residual df"],
)
def test_a_count_below_the_limit_becomes_a_disclosure(request_, small):
    row = RowResult(
        experiment_id="E1", status="computed", family="mean_difference",
        estimate=estimate(**small),
        variants=[VariantResult(variant="winsorized", status="computed", estimate=estimate())],
    )  # fmt: skip
    (out,) = check(result(row), request_).rows
    assert (out.status, out.reason, out.estimate) == ("not_computed", "disclosure", None)
    assert out.variants == [] and out.negative_control is None


def test_a_count_at_the_limit_passes(request_):
    row = RowResult(
        experiment_id="E1", status="computed", family="chi_square",
        estimate=estimate(n_used=5, min_cell=5, residual_df=10),
    )  # fmt: skip
    assert check(result(row), request_).rows[0].status == "computed"


def test_a_small_variant_alone_is_withheld(request_):
    row = RowResult(
        experiment_id="E1", status="computed", family="mean_difference", estimate=estimate(),
        variants=[
            VariantResult(variant="winsorized", status="computed", estimate=estimate(n_used=2))
        ],
    )  # fmt: skip
    (out,) = check(result(row), request_).rows
    assert out.status == "computed"
    assert (out.variants[0].status, out.variants[0].reason) == ("not_computed", "disclosure")
    assert out.variants[0].estimate is None


@pytest.mark.parametrize(
    "bad",
    [
        {"error": "the row with id 17 had income 91000"},
        {"runner_version": "free text"},
        {"split_mask_sha256": "not a digest"},
    ],
)
def test_a_free_string_is_blocked(request_, bad):
    with pytest.raises(FirewallError):
        check(result(**bad), request_)


def test_an_id_that_is_not_in_the_request_is_blocked(request_):
    row = RowResult(experiment_id="alice@example.com", status="not_computed", family="pearson")
    with pytest.raises(FirewallError):
        check(result(row), request_)


def test_a_metric_that_is_not_a_registry_metric_is_blocked(request_):
    row = RowResult(
        experiment_id="E1", status="computed", family="pearson",
        estimate=estimate(metric="row 3 income"),
    )  # fmt: skip
    with pytest.raises(FirewallError):
        check(result(row), request_)


def test_the_error_form_type_in_phase_passes(request_):
    failed = result(status="failed_technical", rows=[], error="HTTPStatusError in download")
    assert check(failed, request_).error == "HTTPStatusError in download"


def test_a_number_that_is_not_finite_is_blocked(request_):
    broken = estimate().model_copy(update={"p_value": float("nan")})
    row = RowResult(experiment_id="E1", status="computed", family="pearson", estimate=broken)
    with pytest.raises(FirewallError):
        check(result(row), request_)
