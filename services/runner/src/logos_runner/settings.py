"""What the worker reads from the environment: where the Platform is, its key, and a work folder.

Every limit of a job comes in the job itself."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


class SettingsError(Exception):
    """A required environment variable is missing."""


@dataclass(frozen=True)
class Settings:
    platform_url: str
    service_key: str
    workdir: Path

    @classmethod
    def from_environment(cls, environ: dict[str, str] | None = None) -> Settings:
        env = os.environ if environ is None else environ
        missing = [
            name
            for name in ("RUNNER_PLATFORM_URL", "RUNNER_SERVICE_KEY", "RUNNER_WORKDIR")
            if not env.get(name)
        ]
        if missing:
            raise SettingsError(f"set {', '.join(missing)} before starting the runner")
        return cls(
            platform_url=env["RUNNER_PLATFORM_URL"].rstrip("/"),
            service_key=env["RUNNER_SERVICE_KEY"],
            workdir=Path(env["RUNNER_WORKDIR"]),
        )
