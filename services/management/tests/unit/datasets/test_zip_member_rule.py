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
