"""What the runner reads from the environment: where the Platform is, how it proves who it is, a
folder, how many jobs run at once, and where a bundle runs.

The runner holds the Platform's service key (``RUNNER_SERVICE_KEY``) and computes the jobs of
Platform-stored files, reading each file from the Platform for the length of its job. It runs
``RUNNER_CONCURRENCY`` jobs at once. Every limit of a job comes in the job itself.
With ``RUNNER_SANDBOX_URL`` set, a bundle runs in the sandbox service (sandboxd) behind
``RUNNER_SANDBOX_KEY``; without it, the runner starts the sandbox image through the local docker
command."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from logos_exec.sandbox import DEFAULT_IMAGE


class SettingsError(Exception):
    """A required environment variable is missing."""


#: Jobs one runner computes at once, unless ``RUNNER_CONCURRENCY`` says otherwise.
DEFAULT_CONCURRENCY = 4


@dataclass(frozen=True)
class Settings:
    platform_url: str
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
        if not env.get("RUNNER_SERVICE_KEY"):
            raise SettingsError("set RUNNER_SERVICE_KEY before starting the runner")
        concurrency = int(env.get("RUNNER_CONCURRENCY") or DEFAULT_CONCURRENCY)
        if concurrency < 1:
            raise SettingsError("RUNNER_CONCURRENCY must be at least 1")
        if env.get("RUNNER_SANDBOX_URL") and not env.get("RUNNER_SANDBOX_KEY"):
            raise SettingsError("set RUNNER_SANDBOX_KEY with RUNNER_SANDBOX_URL")
        return cls(
            platform_url=env["RUNNER_PLATFORM_URL"].rstrip("/"),
            service_key=env["RUNNER_SERVICE_KEY"],
            concurrency=concurrency,
            sandbox_image=env.get("RUNNER_SANDBOX_IMAGE") or DEFAULT_IMAGE,
            sandbox_runtime=env.get("RUNNER_SANDBOX_RUNTIME") or None,
            sandbox_url=(env.get("RUNNER_SANDBOX_URL") or "").rstrip("/") or None,
            sandbox_key=env.get("RUNNER_SANDBOX_KEY") or "",
        )
