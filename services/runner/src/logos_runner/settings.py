"""What the worker reads from the environment: where the Platform is, how it proves who it is, and
a folder.

A cloud worker holds the shared service key and a work folder for the files it downloads. A local
runner holds the token of one registered runner and a home folder for its list of datasets.
Every limit of a job comes in the job itself."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


class SettingsError(Exception):
    """A required environment variable is missing, or the two modes are mixed."""


@dataclass(frozen=True)
class Settings:
    platform_url: str
    service_key: str | None = None
    workdir: Path | None = None
    token: str | None = None
    home: Path | None = None

    @property
    def local(self) -> bool:
        return self.token is not None

    @classmethod
    def from_environment(cls, environ: dict[str, str] | None = None) -> Settings:
        env = os.environ if environ is None else environ
        if not env.get("RUNNER_PLATFORM_URL"):
            raise SettingsError("set RUNNER_PLATFORM_URL before starting the runner")
        platform_url = env["RUNNER_PLATFORM_URL"].rstrip("/")
        key, token = env.get("RUNNER_SERVICE_KEY"), env.get("RUNNER_TOKEN")
        if key and token:
            raise SettingsError("set RUNNER_SERVICE_KEY (cloud) or RUNNER_TOKEN (local), not both")
        if token:
            if not env.get("RUNNER_HOME"):
                raise SettingsError("set RUNNER_HOME with RUNNER_TOKEN before starting the runner")
            return cls(platform_url=platform_url, token=token, home=Path(env["RUNNER_HOME"]))
        if not key:
            raise SettingsError("set RUNNER_SERVICE_KEY (cloud) or RUNNER_TOKEN (local)")
        if not env.get("RUNNER_WORKDIR"):
            raise SettingsError("set RUNNER_WORKDIR with RUNNER_SERVICE_KEY before starting")
        return cls(platform_url=platform_url, service_key=key, workdir=Path(env["RUNNER_WORKDIR"]))
