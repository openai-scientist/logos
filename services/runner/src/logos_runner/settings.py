"""What the runner reads from the environment: where the Platform is, how it proves who it is, a
folder, how many jobs run at once, and where a bundle runs.

The runner has one of two modes. ``local`` (the default) holds the token of one registered runner
and a home folder for its list of datasets: it computes next to files that stay on a machine.
``cloud`` holds the Platform's service key (``RUNNER_SERVICE_KEY``) and computes the jobs of
Platform-stored files, reading each file from the Platform for the length of its job. It runs
``RUNNER_CONCURRENCY`` jobs at once. Every limit of a job comes in the job itself.
With ``RUNNER_SANDBOX_URL`` set, a bundle runs in the sandbox service (sandboxd) behind
``RUNNER_SANDBOX_KEY``; without it, the runner starts the sandbox image through the local docker
command."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from logos_analysis.sandbox import DEFAULT_IMAGE


class SettingsError(Exception):
    """A required environment variable is missing."""


Mode = Literal["local", "cloud"]
#: Jobs one runner computes at once, unless ``RUNNER_CONCURRENCY`` says otherwise.
DEFAULT_CONCURRENCY = 4


@dataclass(frozen=True)
class Settings:
    platform_url: str
    token: str = field(default="", repr=False)
    home: Path = Path(".")
    mode: Mode = "local"
    service_key: str = field(default="", repr=False)
    concurrency: int = DEFAULT_CONCURRENCY
    sandbox_image: str = DEFAULT_IMAGE
    sandbox_runtime: str | None = None  # "runsc" runs each bundle under gVisor
    sandbox_url: str | None = None
    sandbox_key: str = field(default="", repr=False)

    @classmethod
    def from_environment(cls, environ: dict[str, str] | None = None) -> Settings:
        env = os.environ if environ is None else environ
        if not env.get("RUNNER_PLATFORM_URL"):
            raise SettingsError("set RUNNER_PLATFORM_URL before starting the runner")
        mode = env.get("RUNNER_MODE") or "local"
        if mode == "cloud":
            if not env.get("RUNNER_SERVICE_KEY"):
                raise SettingsError("set RUNNER_SERVICE_KEY before starting a cloud runner")
        elif mode == "local":
            if not env.get("RUNNER_TOKEN"):
                raise SettingsError("set RUNNER_TOKEN before starting the runner")
            if not env.get("RUNNER_HOME"):
                raise SettingsError("set RUNNER_HOME with RUNNER_TOKEN before starting the runner")
        else:
            raise SettingsError("RUNNER_MODE is local or cloud")
        concurrency = int(env.get("RUNNER_CONCURRENCY") or DEFAULT_CONCURRENCY)
        if concurrency < 1:
            raise SettingsError("RUNNER_CONCURRENCY must be at least 1")
        if env.get("RUNNER_SANDBOX_URL") and not env.get("RUNNER_SANDBOX_KEY"):
            raise SettingsError("set RUNNER_SANDBOX_KEY with RUNNER_SANDBOX_URL")
        return cls(
            platform_url=env["RUNNER_PLATFORM_URL"].rstrip("/"),
            token=env.get("RUNNER_TOKEN") or "",
            home=Path(env.get("RUNNER_HOME") or "."),
            mode=mode,
            service_key=env.get("RUNNER_SERVICE_KEY") or "",
            concurrency=concurrency,
            sandbox_image=env.get("RUNNER_SANDBOX_IMAGE") or DEFAULT_IMAGE,
            sandbox_runtime=env.get("RUNNER_SANDBOX_RUNTIME") or None,
            sandbox_url=(env.get("RUNNER_SANDBOX_URL") or "").rstrip("/") or None,
            sandbox_key=env.get("RUNNER_SANDBOX_KEY") or "",
        )
