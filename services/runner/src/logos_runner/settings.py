"""What the runner reads from the environment: where the Platform is, how it proves who it is, a
folder, and the sandbox image a bundle runs in.

The runner holds the token of one registered runner and a home folder for its list of datasets.
Every limit of a job comes in the job itself."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from logos_analysis.sandbox import DEFAULT_IMAGE


class SettingsError(Exception):
    """A required environment variable is missing."""


@dataclass(frozen=True)
class Settings:
    platform_url: str
    token: str
    home: Path
    sandbox_image: str = DEFAULT_IMAGE
    sandbox_runtime: str | None = None  # "runsc" runs each bundle under gVisor

    @classmethod
    def from_environment(cls, environ: dict[str, str] | None = None) -> Settings:
        env = os.environ if environ is None else environ
        if not env.get("RUNNER_PLATFORM_URL"):
            raise SettingsError("set RUNNER_PLATFORM_URL before starting the runner")
        if not env.get("RUNNER_TOKEN"):
            raise SettingsError("set RUNNER_TOKEN before starting the runner")
        if not env.get("RUNNER_HOME"):
            raise SettingsError("set RUNNER_HOME with RUNNER_TOKEN before starting the runner")
        return cls(
            platform_url=env["RUNNER_PLATFORM_URL"].rstrip("/"),
            token=env["RUNNER_TOKEN"],
            home=Path(env["RUNNER_HOME"]),
            sandbox_image=env.get("RUNNER_SANDBOX_IMAGE") or DEFAULT_IMAGE,
            sandbox_runtime=env.get("RUNNER_SANDBOX_RUNTIME") or None,
        )
