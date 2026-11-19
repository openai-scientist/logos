import zipfile

import pytest
from logos_engine import StepError

from logos_dataset.reading import read_dataset

# -- codebook with odd headers, zip member rule, unpacked size -----------------------------


def _zip(tmp_path, members: dict[str, bytes | str]):
    path = tmp_path / "z.zip"
    with zipfile.ZipFile(path, "w") as archive:
        for name, content in members.items():
            archive.writestr(name, content)
    return path


def test_a_data_member_over_the_unpacked_limit_is_a_validation_error(tmp_path):
    path = _zip(tmp_path, {"d.csv": "a\n" + "1\n" * 1000})
    with pytest.raises(StepError, match="unpacked") as caught:
        read_dataset(path, "z.zip", max_unpacked_bytes=100)
    assert caught.value.code == "VALIDATION_ERROR"
