import os
import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest

from logos_analysis.sandbox import DEFAULT_IMAGE, Control, DockerSandbox, Limits

IMAGE = os.environ.get("RUNNER_SANDBOX_IMAGE", DEFAULT_IMAGE)


def _sandbox_available() -> bool:
    """Whether this host can start the sandbox: the docker command answers and holds the image.
    A host without them is the sandbox's own ``sandbox_unavailable``, so the rows skip there."""
    if shutil.which("docker") is None:
        return False
    try:
        found = subprocess.run(
            ["docker", "image", "inspect", IMAGE], capture_output=True, timeout=30, check=False
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return found.returncode == 0


sandbox = pytest.mark.skipif(
    not _sandbox_available(),
    reason=f"sandbox_unavailable: no docker or no {IMAGE} image on this host",
)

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


def test_the_docker_command_carries_every_isolation_flag():
    argv = DockerSandbox(image="img:1", memory="2g", cpus="1.5").command("n")
    joined = " ".join(argv)
    for flag in (
        "run -i",
        "--network none",
        "--read-only",
        "--tmpfs /tmp:rw,noexec,nosuid,nodev,size=64m",
        "--user 65534:65534",
        "--cap-drop ALL",
        "--security-opt no-new-privileges",
        "--pids-limit 128",
        "--ulimit nofile=256:256",
        "--memory 2g",
        "--memory-swap 2g",
        "--cpus 1.5",
    ):
        assert flag in joined
    assert "--runtime" not in argv
    assert argv[-1] == "img:1"
    # no host folder reaches the container: the inputs go in on stdin
    assert not any(a in ("-v", "--volume", "--mount") for a in argv)
    runsc = DockerSandbox(runtime="runsc").command("n")
    assert runsc[runsc.index("--runtime") + 1] == "runsc"


@pytest.mark.slow
@sandbox
def test_a_container_runs_the_harness_and_cannot_reach_the_network(tmp_path):
    sandbox = DockerSandbox(image=IMAGE)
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
