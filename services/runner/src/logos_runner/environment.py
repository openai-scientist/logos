"""What computed a job: the runner build, the Python version and the versions of the numeric
libraries the job imported. The result carries it so that a number can be reproduced on the same
environment."""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from importlib import metadata

from logos_contract import JobRequest, JobResult

from logos_runner import __version__

#: The libraries whose version decides a number.
LIBRARIES = ("numpy", "pandas", "scipy", "statsmodels")
BUILD = "runner_build"
PYTHON = "python"


def runtime() -> dict[str, str]:
    """The runner build, the Python version and the version of each library already imported."""
    found = {BUILD: __version__, PYTHON: platform.python_version()}
    for name in LIBRARIES:
        if name in sys.modules:
            found[name] = metadata.version(name)
    return found


def computation_id(request: JobRequest) -> str:
    """The id of the computation that answers ``request`` on this runner build: what it was asked
    and what answered, so two answers with one id came from the same question and the same code."""
    asked = json.dumps(
        request.model_dump(mode="json", by_alias=True), sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(f"{__version__}\n{asked}".encode()).hexdigest()


def recorded(result: JobResult, request: JobRequest) -> JobResult:
    """``result`` with its environment and the id of its computation."""
    return result.model_copy(
        update={"environment": runtime(), "computation_id": computation_id(request)}
    )
