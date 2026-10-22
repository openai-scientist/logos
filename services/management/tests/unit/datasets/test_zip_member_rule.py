import io
import zipfile

import pytest

from management.datasets.csv_inspection import inspect_csv
from management.datasets.table_inspection import (
    MAX_ZIP_MEMBER_BYTES,
    ZipMemberTooLarge,
    inspect_zip,
)


def _zip(members: dict[str, bytes]) -> io.BytesIO:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, content in members.items():
            archive.writestr(name, content)
    return buffer


def test_macos_and_hidden_members_are_not_the_data_file():
    big_junk = b"\x00\x01junk" * 200  # larger than data.csv and not a table
    handle = _zip(
        {
            "__MACOSX/._data.csv": big_junk,
            ".hidden.csv": big_junk,
            "data.csv": b"a,b\n1,2\n3,4\n",
        }
    )
    summary, extension = inspect_zip(handle, 10_000_000)
    assert extension == ".csv"
    assert summary.row_count == 2 and summary.column_names == ["a", "b"]


def test_header_names_are_trimmed_like_the_dataset_engine_trims_them():
    # The dataset engine has the same test: both must give ["age", "gender"].
    summary = inspect_csv(io.BytesIO(b"age, gender\n1,f\n"))
    assert summary.column_names == ["age", "gender"]


def test_a_data_member_larger_than_the_engine_reads_is_refused(monkeypatch):
    handle = _zip({"data.csv": b"a\n1\n"})
    real = zipfile.ZipFile.infolist

    def big(self):
        infos = real(self)
        for info in infos:
            info.file_size = MAX_ZIP_MEMBER_BYTES + 1
        return infos

    monkeypatch.setattr(zipfile.ZipFile, "infolist", big)
    with pytest.raises(ZipMemberTooLarge, match="too large"):
        inspect_zip(handle, 10**12)
