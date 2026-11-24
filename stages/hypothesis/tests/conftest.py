"""Shared fixtures: no fsync in a test."""

from __future__ import annotations

from collections.abc import Iterator

import pytest


@pytest.fixture(scope="session", autouse=True)
def _fast_disk() -> Iterator[None]:
    """Skip work that only costs time in a test: fsync of every engine file."""
    patch = pytest.MonkeyPatch()
    patch.setattr("logos_engine.store.os.fsync", lambda _fd: None)
    yield
    patch.undo()

