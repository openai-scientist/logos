"""The engine HTTP runtime. ``serve`` is the one-line entry point of an engine."""

from __future__ import annotations

import os

import uvicorn

from ..context import ClientFactory
from ..spec import EngineSpec
from .app import capabilities_of, create_app
from .manager import ApiError, RunManager
from .settings import Settings, SettingsError


def serve(spec: EngineSpec, client_factory: ClientFactory) -> None:
    """Read ``<ENGINE_KEY>_*`` settings from the environment and run the engine."""
    settings = Settings.from_env(spec.engine_key, os.environ)
    uvicorn.run(create_app(spec, client_factory, settings), host="0.0.0.0", port=settings.port)


__all__ = [
    "ApiError",
    "RunManager",
    "Settings",
    "SettingsError",
    "capabilities_of",
    "create_app",
    "serve",
]
