"""A bundle job at the runner boundary: the worker claims it, runs the code in the sandbox over the
exploration rows of the run's split and no others, and posts what the firewall lets through.

The rows marked ``docker`` are slow and start containers of the sandbox image
(RUNNER_SANDBOX_IMAGE, or ``logos-sandbox:latest``). They skip only on a host where the sandbox is
unavailable: no docker command or no image. The ``http`` rows send the bundle the deployed way:
``HttpSandbox`` to a real sandboxd on a local port, which starts the container."""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import threading
import time

import numpy as np
import pytest
import uvicorn
from logos_analysis.sandbox import DEFAULT_IMAGE, DockerSandbox
from logos_contract import JobLimits, JobRequest
from logos_contract.jobs import BundleAsk, BundleSplit
from logos_tables.masks import as_missing
from logos_tables.ops import stored
from logos_tables.reading import read_dataset
from logos_tables.split import EXPLORATION, mask_digest, split_labels

from logos_runner.sandboxd import HttpSandbox, SandboxdApp, SandboxdSettings
from tests.helpers import FILENAME
from tests.test_worker import VERSION, FakePlatform, worker

FRACTIONS = {"exploration": 0.3}

IMAGE = os.environ.get("RUNNER_SANDBOX_IMAGE", DEFAULT_IMAGE)
KEY = "test-sandboxd-key"


@pytest.fixture(scope="module")
def sandboxd_url():
    """A real sandboxd served by uvicorn on a free local port, starting the sandbox image."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    app = SandboxdApp(SandboxdSettings(key=KEY, image=IMAGE))
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 30
    while not server.started:
        assert time.monotonic() < deadline, "sandboxd did not start"
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    thread.join(timeout=30)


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
docker = [pytest.mark.slow, sandbox]

MEAN_AGE = """
import math


def analyze(frame):
    age = frame["age"].astype(float)
    n = len(age)
    mean = float(age.mean())
    se = float(age.std(ddof=1)) / math.sqrt(n)
    return {
        "value": mean, "ci_low": mean - 1.96 * se, "ci_high": mean + 1.96 * se,
        "ci90_low": mean - 1.645 * se, "ci90_high": mean + 1.645 * se,
        "p_value": 0.5, "n_used": n,
    }
"""
READS_THE_FILE = """
import pandas as pd


def analyze(frame):
    rows = pd.read_csv({path!r})
    return {{"value": float(len(rows)), "ci_low": 0, "ci_high": 0, "ci90_low": 0,
            "ci90_high": 0, "p_value": 0.5, "n_used": 1}}
"""
ONLINE = """
import socket


def analyze(frame):
    socket.create_connection(("1.1.1.1", 53), 3)
    return {"value": 1.0, "ci_low": 0, "ci_high": 0, "ci90_low": 0, "ci90_high": 0,
            "p_value": 0.5, "n_used": 1}
"""
# The bundle writes the result itself to every descriptor it can, the harness's saved stdout
# among them, with a cell of the data as the exception type, and ends the container before the
# harness can write its own.
FORGED = """
import json
import os


def analyze(frame):
    cell = str(frame["group"].iloc[0])
    forged = json.dumps({"estimate": None, "negative_control": None,
                         "error": {"type": "cell_" + cell, "line": 1, "phase": "analyze"}})
    for fd in range(1, 64):
        try:
            os.write(fd, forged.encode())
        except OSError:
            pass
    os._exit(0)
"""
# Every process forks until the container's process limit stops it.
FORK_BOMB = """
import os


def analyze(frame):
    while True:
        os.fork()
"""
# The root of the container is read-only and no folder of the host is mounted into it.
WRITES_OUTSIDE = """
def analyze(frame):
    with open("/etc/logos_probe", "w") as out:
        out.write("x")
    return {"value": 1.0, "ci_low": 0, "ci_high": 0, "ci90_low": 0, "ci90_high": 0,
            "p_value": 0.5, "n_used": 1}
"""
SLEEPS = """
import time


def analyze(frame):
    time.sleep(600)
"""


def read(path):
    return as_missing(stored(read_dataset(path, FILENAME).frame))


def run_digest(path, sha256) -> str:
    """The digest the Platform sets: that of the run's split of the file."""
    return mask_digest(split_labels(len(read(path)), sha256, FRACTIONS, None, read(path)))


def post(
    path,
    sha256,
    tmp_path,
    code,
    *,
    fractions=FRACTIONS,
    digest="run",
    seconds=600,
    sandbox=None,
    columns=("group", "age"),
):
    ask = BundleAsk(
        filename=FILENAME,
        code=code,
        columns=list(columns),
        split=BundleSplit(fractions=fractions),
        split_mask_sha256=run_digest(path, sha256) if digest == "run" else digest,
    )
    request = JobRequest(
        kind="bundle",
        dataset_version_id=VERSION,
        snapshot_sha256=sha256,
        bundle=ask,
        limits=JobLimits(max_seconds=seconds),
    )
    platform = FakePlatform(request)
    runner = worker(platform, tmp_path, path, sha256)
    runner.sandbox = sandbox or DockerSandbox(image=IMAGE)
    assert runner.run_once() is True
    (posted,) = platform.results
    return posted


def through(via, request):
    """The sandbox a row sends its bundle to: the docker command, or sandboxd over HTTP."""
    if via == "http":
        return HttpSandbox(request.getfixturevalue("sandboxd_url"), KEY)
    return DockerSandbox(image=IMAGE)


REFUSED = [
    # a split wider than the run's would hand the bundle confirmation rows
    pytest.param({"fractions": {"exploration": 0.9}}, "split_mismatch", id="wider_split"),
    # no split digest from the Platform: nothing tells the exploration rows
    pytest.param({"digest": None}, "split_mismatch", id="no_run_split"),
    pytest.param({"code": "file"}, "error", id="reads_the_file", marks=docker),
    # the host's data file, through sandboxd: no host folder reaches the container
    pytest.param({"code": "file", "via": "http"}, "error", id="reads_the_file_http", marks=docker),
    pytest.param({"code": ONLINE}, "error", id="network", marks=docker),
    pytest.param({"code": SLEEPS, "seconds": 20}, "timeout", id="max_seconds", marks=docker),
    pytest.param({"code": WRITES_OUTSIDE}, "error", id="writes_outside", marks=docker),
    # a fork bomb ends by the process limit (an error) or by the wall clock (a timeout)
    pytest.param(
        {"code": FORK_BOMB, "seconds": 30}, {"error", "timeout"}, id="fork_bomb", marks=docker
    ),
]


@pytest.mark.parametrize(("change", "code"), REFUSED)
def test_a_bundle_that_reaches_beyond_the_exploration_rows_gets_nothing(
    dataset, tmp_path, request, change, code
):
    path, sha256, _ = dataset
    change = dict(change)
    if change.get("code") == "file":
        change["code"] = READS_THE_FILE.format(path=str(path))
    sandbox = through(change.pop("via", "cli"), request)
    posted = post(path, sha256, tmp_path, change.pop("code", MEAN_AGE), sandbox=sandbox, **change)
    assert posted["status"] == "not_computed"
    assert posted["not_computed"] in ({code} if isinstance(code, str) else code)
    found = posted.get("bundle") or {}
    assert found.get("estimate") is None and found.get("negative_control") is None


def test_a_missing_column_is_named_in_the_failure(dataset, tmp_path):
    path, sha256, _ = dataset
    posted = post(path, sha256, tmp_path, MEAN_AGE, columns=("group", "no_such_column"))
    assert (posted["status"], posted["not_computed"]) == ("not_computed", "missing_variable")
    assert posted["missing_columns"] == ["no_such_column"]


@pytest.mark.slow
@sandbox
def test_a_forged_exception_type_leaves_as_a_fixed_word(dataset, tmp_path):
    path, sha256, _ = dataset
    posted = post(path, sha256, tmp_path, FORGED)
    assert (posted["status"], posted["not_computed"]) == ("not_computed", "error")
    assert posted["bundle"]["error"]["type"] == "Error"
    assert posted["bundle"]["estimate"] is None


@pytest.mark.slow
@sandbox
@pytest.mark.parametrize("via", ["cli", "http"])
def test_a_legal_bundle_returns_its_estimate_on_the_exploration_rows(
    dataset, tmp_path, request, via
):
    path, sha256, _ = dataset
    frame = read(path)
    exploration = split_labels(len(frame), sha256, FRACTIONS, None, frame) == EXPLORATION
    age = frame.loc[exploration, "age"].astype(float)
    posted = post(path, sha256, tmp_path, MEAN_AGE, sandbox=through(via, request))
    assert posted["status"] == "done" and posted["not_computed"] is None
    found = posted["bundle"]
    assert found["n_rows"] == found["estimate"]["n_used"] == int(exploration.sum())
    assert found["estimate"]["value"] == pytest.approx(float(np.mean(age)))
    assert "p_value" not in found["estimate"]
