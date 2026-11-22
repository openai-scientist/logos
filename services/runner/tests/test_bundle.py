"""A bundle job at the runner boundary: the worker claims it, runs the code in the sandbox over the
exploration rows of the run's split and no others, and posts what the firewall lets through.

The rows marked ``docker`` are slow and start containers of the sandbox image
(RUNNER_SANDBOX_IMAGE, or ``logos-sandbox:latest``). They skip only on a host where the sandbox is
unavailable: no docker command or no image."""

from __future__ import annotations

import os
import shutil
import subprocess

import numpy as np
import pytest
from logos_analysis.sandbox import DEFAULT_IMAGE, DockerSandbox
from logos_contract import JobLimits, JobRequest
from logos_contract.jobs import BundleAsk, BundleSplit
from logos_tables.masks import as_missing
from logos_tables.ops import stored
from logos_tables.reading import read_dataset
from logos_tables.split import EXPLORATION, mask_digest, split_labels

from tests.helpers import FILENAME
from tests.test_worker import VERSION, FakePlatform, worker

FRACTIONS = {"exploration": 0.3}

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
# The bundle writes the result itself, with a cell of the data as the exception type, and ends
# the container before the harness can write its own.
FORGED = """
import json
import os

import pandas as pd

cell = str(pd.read_parquet("/work/input.parquet")["group"].iloc[0])
with open("/out/result.json", "w") as out:
    json.dump({"estimate": None, "negative_control": None,
               "error": {"type": "cell_" + cell, "line": 1, "phase": "analyze"}}, out)
os._exit(0)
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


def post(path, sha256, tmp_path, code, *, fractions=FRACTIONS, digest="run", seconds=600):
    ask = BundleAsk(
        filename=FILENAME,
        code=code,
        columns=["group", "age"],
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
    runner.sandbox = DockerSandbox(image=IMAGE)
    assert runner.run_once() is True
    (posted,) = platform.results
    return posted


REFUSED = [
    # a split wider than the run's would hand the bundle confirmation rows
    pytest.param({"fractions": {"exploration": 0.9}}, "split_mismatch", id="wider_split"),
    # no split digest from the Platform: nothing tells the exploration rows
    pytest.param({"digest": None}, "split_mismatch", id="no_run_split"),
    pytest.param({"code": "file"}, "error", id="reads_the_file", marks=docker),
    pytest.param({"code": ONLINE}, "error", id="network", marks=docker),
    pytest.param({"code": SLEEPS, "seconds": 20}, "timeout", id="max_seconds", marks=docker),
]


@pytest.mark.parametrize(("change", "code"), REFUSED)
def test_a_bundle_that_reaches_beyond_the_exploration_rows_gets_nothing(
    dataset, tmp_path, change, code
):
    path, sha256, _ = dataset
    change = dict(change)
    if change.get("code") == "file":
        change["code"] = READS_THE_FILE.format(path=str(path))
    posted = post(path, sha256, tmp_path, change.pop("code", MEAN_AGE), **change)
    assert (posted["status"], posted["not_computed"]) == ("not_computed", code)
    found = posted.get("bundle") or {}
    assert found.get("estimate") is None and found.get("negative_control") is None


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
def test_a_legal_bundle_returns_its_estimate_on_the_exploration_rows(dataset, tmp_path):
    path, sha256, _ = dataset
    frame = read(path)
    exploration = split_labels(len(frame), sha256, FRACTIONS, None, frame) == EXPLORATION
    age = frame.loc[exploration, "age"].astype(float)
    posted = post(path, sha256, tmp_path, MEAN_AGE)
    assert posted["status"] == "done" and posted["not_computed"] is None
    found = posted["bundle"]
    assert found["n_rows"] == found["estimate"]["n_used"] == int(exploration.sum())
    assert found["estimate"]["value"] == pytest.approx(float(np.mean(age)))
    assert "p_value" not in found["estimate"]
