import io
import os
import zipfile

import httpx
import pytest

from logos_discovery.sources.zipdir import ZipUnreadable, read_member_header, read_zip

URL = "https://example.org/data.zip"
CSV = b"id,name,age\n" + b"1,a,2\n" * 50_000


def build(members: dict[str, bytes], compression: int = zipfile.ZIP_DEFLATED) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression) as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    return buffer.getvalue()


def client_for(body: bytes, honor_range: bool = True) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        spec = request.headers.get("range")
        if not honor_range or spec is None:
            return httpx.Response(200, content=body)
        start, end = spec.removeprefix("bytes=").split("-")
        return httpx.Response(206, content=body[int(start) : int(end) + 1])

    return httpx.Client(transport=httpx.MockTransport(handler))


def listing_of(body: bytes, max_bytes: int = 10_000_000, **kwargs):
    with client_for(body, **kwargs) as client:
        return read_zip(client, URL, len(body), max_bytes)


def test_picks_the_largest_data_member() -> None:
    body = build({"small.csv": b"a,b\n1,2\n", "big.csv": CSV, "readme.txt": b"x" * 10_000_000})
    listing = listing_of(body, max_bytes=10_000_000)
    assert listing is not None
    assert (listing.member, listing.size) == ("big.csv", len(CSV))


def test_central_directory_before_the_last_64_kib() -> None:
    body = build({"big.csv": CSV, "pad.txt": os.urandom(200_000)})
    listing = listing_of(body)
    assert listing is not None and listing.member == "big.csv"


def test_twenty_one_members() -> None:
    body = build({f"f{i}.csv": b"a,b\n" for i in range(21)})
    assert listing_of(body) is None


def test_twenty_members_pass() -> None:
    body = build({f"f{i}.csv": b"a,b\n" for i in range(20)})
    assert listing_of(body) is not None


def test_encrypted_member() -> None:
    body = bytearray(build({"a.csv": b"a,b\n1,2\n"}))
    # Set the encryption bit in the central directory entry.
    at = body.rfind(b"PK\x01\x02")
    body[at + 8] |= 1
    assert listing_of(bytes(body)) is None


def test_path_leaves_the_folder() -> None:
    assert listing_of(build({"../a.csv": b"a,b\n1,2\n"})) is None


def test_junk_only() -> None:
    body = build({"__MACOSX/a.csv": b"x", ".hidden.csv": b"x"})
    assert listing_of(body) is None


def test_total_size_over_the_limit() -> None:
    assert listing_of(build({"a.csv": b"a,b\n" * 100}), max_bytes=10) is None


def test_member_over_the_limit(monkeypatch) -> None:
    monkeypatch.setattr("logos_discovery.sources.zipdir.MAX_ZIP_MEMBER_BYTES", 100)
    assert listing_of(build({"a.csv": b"a,b\n" * 100})) is None


def test_no_data_member() -> None:
    assert listing_of(build({"readme.txt": b"hello", "sheet.xlsx": b"x"})) is None


def test_not_a_zip() -> None:
    assert listing_of(b"not a zip file at all" * 10) is None


def test_ignored_range_means_the_zip_cannot_be_read() -> None:
    with pytest.raises(ZipUnreadable):
        listing_of(build({"a.csv": b"a,b\n1,2\n"}), honor_range=False)


def test_an_unknown_size_means_the_zip_cannot_be_read() -> None:
    with httpx.Client() as client, pytest.raises(ZipUnreadable):
        read_zip(client, URL, None, 10_000_000)


def test_deflated_member_header() -> None:
    body = build({"d.csv": CSV})
    listing = listing_of(body)
    assert listing is not None and listing.method == 8
    with client_for(body) as client:
        assert read_member_header(client, URL, listing, "csv") == ["id", "name", "age"]


def test_stored_member_header() -> None:
    body = build({"d.tsv": b"id\tname\n1\ta\n" * 10_000}, zipfile.ZIP_STORED)
    listing = listing_of(body)
    assert listing is not None and listing.method == 0
    with client_for(body) as client:
        assert read_member_header(client, URL, listing, "tsv") == ["id", "name"]


def test_member_header_for_a_statistical_format() -> None:
    body = build({"d.sav": b"x"})
    listing = listing_of(body)
    assert listing is not None
    with client_for(body) as client:
        assert read_member_header(client, URL, listing, "sav") is None
