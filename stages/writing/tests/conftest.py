import pytest

from .support.data import FakeSources


@pytest.fixture
def sources():
    return FakeSources()
