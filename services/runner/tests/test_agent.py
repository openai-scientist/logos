import hashlib
import importlib.util
import io
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from logos_contract import JobRequest, Plant
from logos_contract.artifacts import ExperimentIndex
from logos_contract.jobs import Bundle

from logos_runner.disclosure import disclose
from logos_runner.execute import agent_trial, execute
from logos_runner.firewall import check
from logos_runner.sandbox import Control, DockerSandbox, Limits, SandboxError
from tests.helpers import SEED, experiment, make_card, make_request, survey, write_csv

_HARNESS = Path(__file__).parents[1] / "sandbox" / "harness.py"
_spec = importlib.util.spec_from_file_location("sandbox_harness", _HARNESS)
harness = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(harness)

OLS = """
import statsmodels.api as sm


def analyze(frame):
    fit = sm.OLS(frame["y"], sm.add_constant(frame[["age"]])).fit()
    low, high = fit.conf_int(0.05).loc["age"]
    low90, high90 = fit.conf_int(0.10).loc["age"]
    return {
        "value": fit.params["age"], "ci_low": low, "ci_high": high,
        "ci90_low": low90, "ci90_high": high90,
        "p_value": fit.pvalues["age"], "n_used": int(fit.nobs),
    }
"""
UNDECLARED = OLS.replace('frame[["age"]]', 'frame[["liked"]]')
NOT_AN_ESTIMATE = "def analyze(frame):\n    return {'value': float('nan')}\n"
RAISES = "def analyze(frame):\n    x = 1\n    raise ValueError('secret cell 42')\n"


class HarnessSandbox:
    """Runs the harness in this process: the same code the image runs, without Docker."""

    def __init__(self, tmp_path: Path) -> None:
        self.tmp_path = tmp_path
        self.calls: list[Limits] = []

    def run(self, code: str, parquet: bytes, limits: Limits):
        self.calls.append(limits)
        work, out = self.tmp_path / "work", self.tmp_path / "out"
        work.mkdir(parents=True, exist_ok=True)
        out.mkdir(exist_ok=True)
        (work / "bundle.py").write_text(code)
        (work / "input.parquet").write_bytes(parquet)
        control = limits.control
        params = None if control is None else control.__dict__
        (work / "params.json").write_text(json.dumps({"control": params}))
        return harness.run(work, out)


def agent_row(**changes):
    fields = {
        "family": None,
        "method": "slope of y on age",
        "metric": "ols_slope",
        "outcome": ["y"],
        "exposure": ["age"],
        "reference_level": None,
    }
    return experiment("A1", **(fields | changes))


def bundle(code: str, experiment_id: str = "A1") -> Bundle:
    return Bundle(
        experiment_id=experiment_id, code=code, sha256=hashlib.sha256(code.encode()).hexdigest()
    )


def trial_request(code: str, direction: int, **changes) -> JobRequest:
    return JobRequest(
        kind="agent_trial",
        dataset_version_id="00000000-0000-0000-0000-000000000001",
        snapshot_sha256="0" * 64,
        spec=ExperimentIndex(plan_sha256="1" * 64, experiments=[agent_row(**changes)]),
        card=make_card("0" * 64),
        seed=SEED,
        bundles=[bundle(code)],
        plant=Plant(direction=direction, seed=3),
    )


def frame_files(tmp_path: Path, code: str, control=None, frame=None):
    work, out = tmp_path / "work", tmp_path / "out"
    work.mkdir(parents=True)
    out.mkdir()
    (work / "bundle.py").write_text(code)
    if frame is None:
        rng = np.random.default_rng(1)
        age = rng.normal(40, 10, 200)
        frame = pd.DataFrame({"age": age, "y": 0.3 * age + rng.normal(0, 5, 200)})
    frame.to_parquet(work / "input.parquet")
    (work / "params.json").write_text(json.dumps({"control": control}))
    return work, out


# -- the harness -------------------------------------------------------------------------------


def test_the_harness_returns_the_estimate_and_the_negative_control_of_a_good_bundle(tmp_path):
    control = {"exposure": ["age"], "k": 10, "seed": 2, "alpha": 0.05}
    work, out = frame_files(tmp_path, OLS, control)
    result = harness.run(work, out)
    assert result["error"] is None
    assert result["estimate"]["value"] == pytest.approx(0.3, abs=0.15)
    assert result["negative_control"]["k"] == 10
    assert result["negative_control"]["n_significant"] <= 3
    assert json.loads((out / "result.json").read_text()) == result


def test_a_column_the_frame_does_not_have_is_an_undeclared_column(tmp_path):
    frame = pd.DataFrame({"age": [1.0, 2.0, 3.0], "y": [1.0, 2.0, 4.0]})
    work, out = frame_files(tmp_path, UNDECLARED, frame=frame)
    result = harness.run(work, out)
    assert result["estimate"] is None
    assert result["error"] == {"type": "undeclared_column", "line": 6, "phase": "analyze"}


def test_a_bad_output_is_bad_output_and_a_raise_keeps_only_its_type_and_line(tmp_path):
    work, out = frame_files(tmp_path / "first", NOT_AN_ESTIMATE)
    assert harness.run(work, out)["error"]["type"] == "BadOutput"
    work, out = frame_files(tmp_path / "second", RAISES)
    result = harness.run(work, out)
    assert result["error"] == {"type": "ValueError", "line": 3, "phase": "analyze"}
    assert "secret" not in json.dumps(result)


# -- the sandbox -------------------------------------------------------------------------------


def test_the_docker_command_carries_every_isolation_flag(tmp_path):
    argv = DockerSandbox(image="img:1", memory="2g", cpus="1.5").command("n", tmp_path, tmp_path)
    joined = " ".join(argv)
    for flag in (
        "--network none",
        "--read-only",
        "--tmpfs /tmp",
        "--user 65534:65534",
        "--cap-drop ALL",
        "--pids-limit 128",
        "--memory 2g",
        "--cpus 1.5",
    ):
        assert flag in joined
    assert "--runtime" not in argv
    assert argv[-1] == "img:1"
    assert any(a.endswith("target=/work,readonly") for a in argv)
    runsc = DockerSandbox(runtime="runsc").command("n", tmp_path, tmp_path)
    assert runsc[runsc.index("--runtime") + 1] == "runsc"


def test_a_host_without_docker_is_sandbox_unavailable(monkeypatch):
    def missing(*args, **kwargs):
        raise FileNotFoundError("docker")

    monkeypatch.setattr(subprocess, "run", missing)
    result = DockerSandbox().run("def analyze(f): pass", b"", Limits(5))
    assert result == SandboxError("sandbox_unavailable", "the docker command is not installed")


def test_a_daemon_that_is_down_is_sandbox_unavailable(monkeypatch):
    monkeypatch.setattr(
        subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 125, b"", b"")
    )
    assert DockerSandbox().run("", b"", Limits(5)).kind == "sandbox_unavailable"


def test_a_bundle_never_runs_without_a_sandbox(tmp_path):
    request, path = execute_request(tmp_path)
    (row,) = execute(request, path).rows
    assert (row.status, row.reason) == ("not_computed", "sandbox_unavailable")


# -- agent_trial -------------------------------------------------------------------------------


@pytest.mark.parametrize(("direction", "sign"), [(1, 1), (-1, -1)])
def test_a_planted_effect_moves_the_estimate_in_its_direction(tmp_path, direction, sign):
    result = agent_trial(trial_request(OLS, direction), HarnessSandbox(tmp_path))
    (row,) = result.rows
    assert row.status == "computed" and row.computed_by == "sealed_agent_code"
    assert row.estimate.value * sign > 0 and row.estimate.p_value < 0.05


def test_a_null_plant_does_not_find_an_effect(tmp_path):
    (row,) = agent_trial(trial_request(OLS, 0), HarnessSandbox(tmp_path)).rows
    assert row.estimate.p_value > 0.01


def test_a_planted_effect_on_a_binary_outcome_moves_the_log_odds(tmp_path):
    code = OLS.replace('frame["y"]', '(frame["liked"] == "yes").astype(float)')
    values = {}
    for direction in (1, -1):
        request = trial_request(code, direction, outcome=["liked"], event_level="yes")
        (row,) = agent_trial(request, HarnessSandbox(tmp_path / str(direction))).rows
        values[direction] = row.estimate.value
    assert values[1] > 0 > values[-1]


def test_a_trial_reports_the_exception_type_and_phase_of_a_failing_bundle(tmp_path):
    result = agent_trial(trial_request(RAISES, 1), HarnessSandbox(tmp_path))
    assert result.error == "ValueError in analyze"
    assert result.rows[0].reason == "error"


def test_a_trial_bundle_that_reads_an_undeclared_column_is_not_computed(tmp_path):
    result = agent_trial(trial_request(UNDECLARED, 1), HarnessSandbox(tmp_path))
    assert result.rows[0].reason == "undeclared_column"


# -- execute with a bundle ---------------------------------------------------------------------


def execute_request(tmp_path, code=OLS):
    path, sha256 = write_csv(survey(), tmp_path)
    request = make_request(make_card(sha256), sha256, [agent_row()])
    return request.model_copy(update={"bundles": [bundle(code)]}), path


def test_a_bundle_whose_bytes_do_not_hash_to_its_sha256_is_a_bundle_mismatch(tmp_path):
    request, path = execute_request(tmp_path)
    forged = Bundle.model_construct(experiment_id="A1", code=OLS + "# x", sha256=bundle(OLS).sha256)
    request = request.model_copy(update={"bundles": [forged]})
    sandbox = HarnessSandbox(tmp_path / "box")
    (row,) = execute(request, path, sandbox).rows
    assert (row.status, row.reason) == ("not_computed", "bundle_mismatch")
    assert sandbox.calls == []


def test_a_sealed_bundle_gives_an_evidence_row_with_its_negative_control(tmp_path):
    request, path = execute_request(tmp_path)
    result = check(execute(request, path, HarnessSandbox(tmp_path / "box")), request)
    (row,) = result.rows
    assert row.status == "computed" and row.computed_by == "sealed_agent_code"
    assert row.family is None and row.estimate.metric == "ols_slope"
    assert row.negative_control.k == request.limits.negative_control_k
    assert row.variants == []


def test_an_agent_row_is_given_only_its_declared_columns(tmp_path):
    request, path = execute_request(tmp_path)
    seen = []

    class Spy(HarnessSandbox):
        def run(self, code, parquet, limits):
            seen.append(list(pd.read_parquet(io.BytesIO(parquet)).columns))
            return super().run(code, parquet, limits)

    execute(request, path, Spy(tmp_path / "box"))
    assert seen == [["y", "age"]]


def test_strict_disclosure_rounds_the_counts_of_an_agent_row(tmp_path):
    request, path = execute_request(tmp_path)
    request = request.model_copy(update={"disclosure": "strict"})
    result = check(execute(request, path, HarnessSandbox(tmp_path / "box")), request)
    shown = disclose(result, request, {})
    assert shown.rows[0].estimate.n_used % 10 == 0


# -- a real container --------------------------------------------------------------------------


@pytest.mark.live
@pytest.mark.skipif(os.environ.get("LOGOS_SANDBOX_LIVE") != "1", reason="set LOGOS_SANDBOX_LIVE=1")
def test_a_container_runs_the_harness_and_cannot_reach_the_network(tmp_path):
    sandbox = DockerSandbox(image=os.environ.get("RUNNER_SANDBOX_IMAGE", "logos-sandbox:latest"))
    rng = np.random.default_rng(1)
    age = rng.normal(40, 10, 200)
    frame = pd.DataFrame({"age": age, "y": 0.3 * age + rng.normal(0, 5, 200)})
    path = tmp_path / "f.parquet"
    frame.to_parquet(path)
    result = sandbox.run(OLS, path.read_bytes(), Limits(120, Control(["age"], 5, 1, 0.05)))
    assert result["error"] is None and result["negative_control"]["k"] == 5
    online = (
        "import socket\ndef analyze(frame):\n    socket.create_connection(('1.1.1.1', 53), 3)\n"
    )
    blocked = sandbox.run(online, path.read_bytes(), Limits(120))
    assert blocked["estimate"] is None and blocked["error"]["type"] != ""


def test_a_trial_returns_the_negative_control_of_each_bundle(tmp_path):
    request = trial_request(OLS, 0)
    (row,) = agent_trial(request, HarnessSandbox(tmp_path)).rows
    assert row.negative_control.k == request.limits.negative_control_k
