import os
import subprocess

import numpy as np
import pandas as pd
import pytest

from logos_analysis.sandbox import Control, DockerSandbox, Limits, SandboxError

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
