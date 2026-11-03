import pytest
from logos_contract import JobResult
from logos_contract.jobs import TableAsk, TableCall

from logos_runner import __version__
from logos_runner.firewall import FirewallError, check
from tests.helpers import FILENAME
from tests.test_table import make_request


@pytest.fixture
def request_():
    return make_request("0" * 64, TableAsk(filename=FILENAME, calls=[TableCall(op="hash")]))


def result(**changes) -> JobResult:
    fields = dict(status="done", table=[{"hash": "0" * 64}], runner_version=__version__)
    return JobResult(**(fields | changes))


def test_a_clean_result_passes_unchanged(request_):
    assert check(result(), request_) == result()


@pytest.mark.parametrize(
    "bad",
    [
        {"error": "the row with id 17 had income 91000"},
        {"runner_version": "free text"},
    ],
)
def test_a_free_string_is_blocked(request_, bad):
    with pytest.raises(FirewallError):
        check(result(**bad), request_)


def test_the_error_form_type_in_phase_passes(request_):
    failed = result(status="failed_technical", table=None, error="HTTPStatusError in download")
    assert check(failed, request_).error == "HTTPStatusError in download"


def test_a_negative_number_in_a_table_answer_is_blocked(request_):
    with pytest.raises(FirewallError):
        check(result(table=[{"rows": -3}]), request_)
