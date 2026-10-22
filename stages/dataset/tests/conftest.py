from collections.abc import Iterator

import pytest

from logos_dataset.settings import DatasetSettings
from tests.fixtures import make


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "df: runs the real Data Formulator (extra df); opt-in")


@pytest.fixture(scope="session", autouse=True)
def _no_fsync() -> Iterator[None]:
    """Every engine file is fsynced; a test run does not need to survive a crash."""
    patch = pytest.MonkeyPatch()
    patch.setattr("os.fsync", lambda _fd: None)
    yield
    patch.undo()


@pytest.fixture
def settings() -> DatasetSettings:
    return DatasetSettings()


@pytest.fixture
def so_csv(tmp_path):
    path = tmp_path / "so.csv"
    path.write_bytes(make.so_csv_bytes())
    return path


@pytest.fixture
def so_zip(tmp_path):
    path = tmp_path / "so.zip"
    path.write_bytes(make.so_zip_bytes())
    return path


@pytest.fixture
def sav_file(tmp_path):
    return make.write_sav(tmp_path / "survey.sav")


@pytest.fixture
def xlsx_file(tmp_path):
    return make.write_xlsx(tmp_path / "book.xlsx")
