"""What computed a job: the runner build, the Python version and the versions of the numeric
libraries the job imported. The result carries it so that a number can be reproduced on the same
environment."""

from __future__ import annotations

import platform
import sys
from importlib import metadata

from logos_contract import JobResult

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


def recorded(result: JobResult) -> JobResult:
    """``result`` with its environment."""
    return result.model_copy(update={"environment": runtime()})
