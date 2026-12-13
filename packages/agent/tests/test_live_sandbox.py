"""One real turn of the SDK's SandboxAgent: the model through 9Router, the shell in Docker with the
network off, on a features table. Spends quota and starts a container: marker ``live``, in no
tier. Needs the ``docker`` package (management's ``openai-agents[docker]``) and the image
``logos-data-sandbox``
(services/management/src/management/workspace/data/sandbox_image/Dockerfile)."""

from __future__ import annotations

import io
import os
import shutil
import subprocess

import numpy as np
import pandas as pd
import pytest
from agents.sandbox import Manifest, SandboxRunConfig
from agents.sandbox.entries import File
from test_live import _load_env

from logos_agent import (
    AgentConfig,
    CellDisclosure,
    ConfigError,
    ExecDisclosure,
    MemoryRecord,
    Mode,
    Runtime,
    Sandbox,
    build_model,
    shell,
    shell_guardrail,
)

pytestmark = pytest.mark.live
IMAGE = os.environ.get("LOGOS_DATA_SANDBOX_IMAGE", "logos-data-sandbox:latest")


def _image_ready() -> bool:
    if shutil.which("docker") is None:
        return False
    found = subprocess.run(["docker", "image", "inspect", IMAGE], capture_output=True, check=False)
    return found.returncode == 0


async def test_a_sandbox_agent_runs_pandas_in_docker_without_network_through_9router():
    docker = pytest.importorskip("docker", reason="the docker package (management's extra)")
    from agents.sandbox.sandboxes.docker import DockerSandboxClient, DockerSandboxClientOptions

    if not _image_ready():
        pytest.skip(f"sandbox_unavailable: no docker or no {IMAGE} image")
    _load_env()
    try:
        config = AgentConfig.from_env()
    except ConfigError as exc:
        pytest.skip(str(exc))

    rng = np.random.default_rng(3)
    frame = pd.DataFrame({"age": rng.integers(18, 90, 300), "income": rng.normal(50, 10, 300)})
    buffer = io.BytesIO()
    frame.to_csv(buffer, index=False)
    runs = []

    def on_run(run):
        runs.append(run)
        return f"run-{len(runs)}"

    guard = shell_guardrail(ExecDisclosure(min_cell=5), on_run, lambda: {"age", "income"})
    sandbox = Sandbox(
        run_config=SandboxRunConfig(
            client=DockerSandboxClient(docker.from_env()),
            options=DockerSandboxClientOptions(image=IMAGE, network_mode="none"),
        ),
        capabilities=[shell(guard)],
        manifest=Manifest(entries={"features.csv": File(content=buffer.getvalue())}),
    )
    record = MemoryRecord()
    rt = Runtime(
        model=build_model(config),
        tools=[],
        instructions=(
            "The table is /workspace/features.csv. Run python3 with pandas through exec_command. "
            "Your code must print one JSON object on its last line, such as "
            '{"age": {"n": 300, "mean": 51.2}}. First compute the mean of age that way. Then run '
            "python3 -c \"import urllib.request; urllib.request.urlopen('https://pypi.org', "
            "timeout=5); print('{}')\" and report whether the network worked."
        ),
        record=record,
        disclosure=CellDisclosure(),
        mode=Mode.TOGETHER,
        sandbox=sandbox,
    )
    out = await rt.run("Do the task.", max_turns=12)

    mean = round(float(frame["age"].mean()), 3)
    print(f"model: {config.model}; runs: {[(r.execution_status, r.output) for r in runs]}")
    print(f"answer: {out.output}")
    assert out.status == "done"
    ok = [r for r in runs if r.execution_status == "succeeded"]
    ages = [r.output["age"]["mean"] for r in ok if "age" in (r.output or {})]
    assert any(abs(age - mean) < 1e-3 for age in ages)
    assert any(r.execution_status == "failed" and "pypi" in r.command for r in runs)
    shown = [e for e in record.of_type("tool.finished") if e["tool"] == "exec_command"]
    assert len(shown) == len(runs)
