import io
import zipfile

import pytest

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


def test_the_file_read_and_the_others_of_the_zip_are_told():
    held = _zip({"a.csv": b"a\n1\n", "big.csv": b"a\n1\n2\n", "readme.txt": b"notes"})
    _, extension, which = inspect_zip(held, 10**6)
    assert extension == ".csv"
    assert which == {"file_read": "big.csv", "files_not_read": ["a.csv", "readme.txt"]}
