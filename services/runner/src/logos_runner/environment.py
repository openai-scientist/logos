"""What computed a job: the runner build, the Python version, the versions of the numeric
libraries the job imported and, when a sandbox ran, the digest of the sandbox image. The result
carries it so that a number can be reproduced on the same environment."""

from __future__ import annotations

import platform
import re
import subprocess
import sys
from importlib import metadata

from logos_contract import JobResult

from logos_runner import __version__

#: The libraries whose version decides a number.
LIBRARIES = ("numpy", "pandas", "scipy", "statsmodels")
BUILD = "runner_build"
PYTHON = "python"
SANDBOX = "sandbox_image"
SANDBOX_DIGEST = re.compile(r"^sha256:[0-9a-f]{64}$")
_DOCKER_SECONDS = 15.0


def runtime() -> dict[str, str]:
    """The runner build, the Python version and the version of each library already imported."""
    found = {BUILD: __version__, PYTHON: platform.python_version()}
    for name in LIBRARIES:
        if name in sys.modules:
            found[name] = metadata.version(name)
    return found


def sandbox_digest(image: str) -> str | None:
    """The ``sha256:`` id of the local image, or None when Docker cannot tell."""
    try:
        done = subprocess.run(
            ["docker", "image", "inspect", "--format", "{{.Id}}", image],
            capture_output=True,
            text=True,
            timeout=_DOCKER_SECONDS,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    digest = done.stdout.strip()
    return digest if done.returncode == 0 and SANDBOX_DIGEST.match(digest) else None


def ran_in_sandbox(result: JobResult) -> bool:
    return any(row.computed_by == "sealed_agent_code" for row in result.rows)


def recorded(result: JobResult, digest: str | None) -> JobResult:
    """``result`` with its environment; ``digest`` is the sandbox image's, used when a row of the
    result ran in the sandbox."""
    environment = runtime()
    if digest is not None and ran_in_sandbox(result):
        environment[SANDBOX] = digest
    return result.model_copy(update={"environment": environment})
