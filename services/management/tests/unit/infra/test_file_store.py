import pytest

from management.infra.file_store import LocalFileStore, attachment_headers, safe_filename


async def _chunks(*parts: bytes):
    for part in parts:
        yield part


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["../outside.csv", "/etc/passwd", "a/../../b", ""])
async def test_local_store_rejects_keys_outside_its_root(tmp_path, key: str) -> None:
    store = LocalFileStore(tmp_path / "root")
    with pytest.raises(ValueError):
        await store.put(key, _chunks(b"x"))
    assert not (tmp_path / "outside.csv").exists()


def test_download_names_cannot_break_out_of_the_header() -> None:
    assert safe_filename("../../etc/pass\r\nwd", "x") == "passwd"
    assert safe_filename('C:\\data\\my "file".csv', "x") == "my file.csv"
    assert safe_filename("  ", "dataset.csv") == "dataset.csv"
    headers = attachment_headers("điểm;1.csv")
    assert headers["X-Content-Type-Options"] == "nosniff"
    assert headers["Content-Disposition"].startswith('attachment; filename="')
    assert "\n" not in headers["Content-Disposition"]
    assert "filename*=UTF-8''%C4%91i%E1%BB%83m%3B1.csv" in headers["Content-Disposition"]
