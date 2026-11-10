import platform
import subprocess
import sys
from importlib import metadata

import pytest
from logos_contract import JobResult
from logos_contract.jobs import TableAsk, TableCall

from logos_runner import __version__, environment
from logos_runner.environment import (
    BUILD,
    LIBRARIES,
    PYTHON,
    SANDBOX,
    ran_in_sandbox,
    recorded,
    runtime,
    sandbox_digest,
)
from logos_runner.firewall import FirewallError, check
from tests.helpers import FILENAME
from tests.test_agent import HarnessSandbox, execute_request
from tests.test_local import LocalPlatform, local_worker
from tests.test_table import make_request

DIGEST = "sha256:" + "ab" * 32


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
    assert SANDBOX not in env
    assert set(env) <= {BUILD, PYTHON, *LIBRARIES}


def test_a_library_that_was_not_imported_is_not_named(monkeypatch):
    monkeypatch.delitem(sys.modules, "statsmodels", raising=False)
    assert "statsmodels" not in runtime()


# -- the sandbox -------------------------------------------------------------------------------


def test_a_sandbox_job_records_the_image_digest(tmp_path, monkeypatch):
    monkeypatch.setattr("logos_runner.worker.sandbox_digest", lambda image: DIGEST)
    request, path = execute_request(tmp_path)
    platform_ = LocalPlatform(request)
    worker = local_worker(platform_, tmp_path, path, request.snapshot_sha256)
    worker.sandbox, worker.sandbox_image = HarnessSandbox(tmp_path / "box"), "logos-sandbox:latest"
    assert worker.run_once()
    (posted,) = platform_.results
    assert posted["rows"][0]["computed_by"] == "sealed_agent_code"
    assert posted["environment"][SANDBOX] == DIGEST
    assert posted["environment"][PYTHON] == platform.python_version()


def test_a_job_that_ran_no_sandbox_records_no_digest():
    assert not ran_in_sandbox(bare())
    assert SANDBOX not in recorded(bare(), DIGEST).environment


def test_the_digest_is_the_local_image_id(monkeypatch):
    def run(argv, **_):
        assert argv[:3] == ["docker", "image", "inspect"]
        return subprocess.CompletedProcess(argv, 0, stdout=DIGEST + "\n", stderr="")

    monkeypatch.setattr(environment.subprocess, "run", run)
    assert sandbox_digest("logos-sandbox:latest") == DIGEST


@pytest.mark.parametrize("failure", [FileNotFoundError(), subprocess.TimeoutExpired("docker", 1)])
def test_a_host_without_docker_has_no_digest(monkeypatch, failure):
    def run(*_, **__):
        raise failure

    monkeypatch.setattr(environment.subprocess, "run", run)
    assert sandbox_digest("logos-sandbox:latest") is None


def test_an_output_that_is_not_a_digest_is_no_digest(monkeypatch):
    def run(argv, **_):
        return subprocess.CompletedProcess(argv, 0, stdout="Jane Doe", stderr="")

    monkeypatch.setattr(environment.subprocess, "run", run)
    assert sandbox_digest("logos-sandbox:latest") is None


# -- the firewall ------------------------------------------------------------------------------


def table_request():
    ask = TableAsk(filename=FILENAME, calls=[TableCall(op="hash")])
    return make_request("0" * 64, ask)


def table_result(environment_):
    return bare(table=[{"hash": "0" * 64}], environment=environment_)


def test_the_firewall_lets_this_runners_environment_and_a_digest_through():
    request = table_request()
    ok = {**runtime(), SANDBOX: DIGEST}
    assert check(table_result(ok), request).environment == ok  # positive control


@pytest.mark.parametrize(
    "bad",
    [
        {PYTHON: "Jane Doe, 34 Elm Street"},
        {PYTHON: "9.9.9"},
        {"numpy": "1.2.3"},
        {"scipy_data": "1.0"},
        {SANDBOX: "sha256:xyz"},
        {SANDBOX: "Jane Doe"},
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
