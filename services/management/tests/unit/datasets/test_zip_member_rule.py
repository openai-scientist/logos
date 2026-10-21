import io
import zipfile

from management.datasets.table_inspection import inspect_zip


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
