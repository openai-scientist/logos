import platform
import sys
from importlib import metadata

import pytest
from logos_contract import JobResult
from logos_contract.jobs import TableAsk, TableCall

from logos_runner import __version__
from logos_runner.environment import BUILD, LIBRARIES, PYTHON, recorded, runtime
from logos_runner.firewall import FirewallError, check
from tests.helpers import FILENAME
from tests.test_local import LocalPlatform, local_worker
from tests.test_table import make_request


def bare(**changes) -> JobResult:
    return JobResult(status="done", runner_version=__version__, **changes)


# -- the table job -----------------------------------------------------------------------------


def test_a_table_job_records_the_versions_it_imported(dataset, tmp_path):
    path, sha256, _ = dataset
    platform_ = LocalPlatform(make_request(sha256))
    assert local_worker(platform_, tmp_path, path, sha256).run_once()
    (posted,) = platform_.results
    env = posted["environment"]
    assert env[BUILD] == __version__
    assert env[PYTHON] == platform.python_version()
    # the table operations import numpy and pandas; the job names what it used, with real versions
    assert env["numpy"] == metadata.version("numpy")
    assert env["pandas"] == metadata.version("pandas")
    assert set(env) <= {BUILD, PYTHON, *LIBRARIES}


def test_a_library_that_was_not_imported_is_not_named(monkeypatch):
    monkeypatch.delitem(sys.modules, "statsmodels", raising=False)
    assert "statsmodels" not in runtime()


def test_a_recorded_result_carries_the_runtime():
    assert recorded(bare()).environment == runtime()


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


def test_a_result_without_an_environment_still_validates():
    old = bare(table=[{"hash": "0" * 64}]).model_dump(mode="json")
    del old["environment"]
    assert JobResult.model_validate(old).environment is None
    assert check(JobResult.model_validate(old), table_request()).environment is None
