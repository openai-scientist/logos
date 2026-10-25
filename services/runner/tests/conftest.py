import pytest

from tests.helpers import make_card, survey, write_csv


@pytest.fixture
def dataset(tmp_path):
    """The seeded survey file, its sha256 and its data card."""
    path, sha256 = write_csv(survey(), tmp_path)
    return path, sha256, make_card(sha256)
