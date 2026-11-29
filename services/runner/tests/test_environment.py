
import pytest
from logos_contract import JobResult
from logos_contract.jobs import TableAsk, TableCall

from logos_runner import __version__
from logos_runner.environment import BUILD, PYTHON, runtime
from logos_runner.firewall import FirewallError, check
from tests.helpers import FILENAME
from tests.test_table import make_request


def bare(**changes) -> JobResult:
    return JobResult(status="done", runner_version=__version__, **changes)


# -- the table job -----------------------------------------------------------------------------


# -- the firewall ------------------------------------------------------------------------------


def table_request():
    ask = TableAsk(filename=FILENAME, calls=[TableCall(op="hash")])
    return make_request("0" * 64, ask)


def table_result(environment_):
    return bare(table=[{"hash": "0" * 64}], environment=environment_)


def test_the_firewall_lets_this_runners_environment_through():
    request = table_request()
    ok = runtime()
    assert check(table_result(ok), request).environment == ok  # positive control


@pytest.mark.parametrize(
    "bad",
    [
        {PYTHON: "Jane Doe, 34 Elm Street"},
        {PYTHON: "9.9.9"},
        {"numpy": "1.2.3"},
        {"scipy_data": "1.0"},
        {"sandbox_image": "sha256:" + "ab" * 32},
        {BUILD: "0.0.1"},
    ],
)
def test_the_firewall_refuses_an_environment_that_is_not_this_runners(bad):
    with pytest.raises(FirewallError, match="environment"):
        check(table_result(bad), table_request())
