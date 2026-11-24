import zipfile

import pytest

from logos_tables.reading import TableError, read_table


def _zip(tmp_path, members: dict[str, bytes | str]):
    path = tmp_path / "z.zip"
    with zipfile.ZipFile(path, "w") as archive:
        for name, content in members.items():
            archive.writestr(name, content)
    return path


@pytest.mark.parametrize("name", ["../evil.csv", "/abs/evil.csv", "a/../../evil.csv"])
def test_zip_with_unsafe_paths_is_refused(tmp_path, name):
    path = _zip(tmp_path, {name: "a,b\n1,2\n"})
    with pytest.raises(TableError, match="unsafe path"):
        read_table(path, "z.zip")


def test_zip_with_too_many_members_is_refused(tmp_path):
    path = _zip(tmp_path, {f"f{i}.csv": "a\n1\n" for i in range(21)})
    with pytest.raises(TableError, match="at most 20"):
        read_table(path, "z.zip")


def test_a_data_member_over_the_unpacked_limit_is_refused_before_reading(tmp_path, monkeypatch):
    path = _zip(tmp_path, {"d.csv": "a\n" + "1\n" * 1000})
    called = []
    monkeypatch.setattr("logos_tables.reading._read_one", lambda *a: called.append(a))
    with pytest.raises(TableError, match="unpacked"):
        read_table(path, "z.zip", max_unpacked_bytes=100)
    assert not called
