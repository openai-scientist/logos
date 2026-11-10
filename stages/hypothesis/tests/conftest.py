"""Shared fixtures: no fsync in a test, and no network for the engine's decisions."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest


@pytest.fixture(scope="session", autouse=True)
def _fast_disk() -> Iterator[None]:
    """Skip work that only costs time in a test: fsync of every engine file."""
    patch = pytest.MonkeyPatch()
    patch.setattr("logos_engine.store.os.fsync", lambda _fd: None)
    yield
    patch.undo()


class _RefusingTypeSafe:
    """Answers like TypeSafe does for the harness' made-up key: refused, so the decision falls
    through to the LLM. Without it every decision sent a real request over the network."""

    def system_one(self, **_: Any) -> Any:
        raise PermissionError("TypeSafe refused the API key")


@pytest.fixture(autouse=True)
def _no_typesafe_network(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib

    # `logos_engine.decide` is also the function, so the module is imported by name
    monkeypatch.setattr(
        importlib.import_module("logos_engine.decide"),
        "_typesafe_client",
        lambda _key: _RefusingTypeSafe(),
    )
