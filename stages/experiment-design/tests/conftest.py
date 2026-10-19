from collections.abc import Iterator

import pytest


@pytest.fixture(scope="session", autouse=True)
def _no_fsync() -> Iterator[None]:
    """Every engine and workspace file is fsynced; a test run does not need to survive a crash."""
    patch = pytest.MonkeyPatch()
    patch.setattr("os.fsync", lambda _fd: None)
    yield
    patch.undo()
