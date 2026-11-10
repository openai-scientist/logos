import httpx
import pytest

from logos_discovery.prompts import MAX_COLUMNS_SENT
from logos_discovery.sources.header import read_header


def serve(body: bytes, content_type: str = "text/csv", honor_range: bool = True):
    def handler(request: httpx.Request) -> httpx.Response:
        if honor_range and "range" in request.headers:
            return httpx.Response(206, content=body[:65536], headers={"content-type": content_type})
        return httpx.Response(200, content=body, headers={"content-type": content_type})

    return httpx.Client(transport=httpx.MockTransport(handler))


def header_of(body: bytes, fmt: str = "csv", **kwargs):
    with serve(body, **kwargs) as client:
        return read_header(client, "https://example.org/f", fmt)


def test_comma() -> None:
    assert header_of(b'id,"name",age\r\n1,a,2\n') == ["id", "name", "age"]


def test_semicolon() -> None:
    assert header_of(b"id;name;age\n1;a;2\n") == ["id", "name", "age"]


def test_tsv() -> None:
    assert header_of(b"id\tname, full\tage\n1\ta\t2\n", "tsv") == ["id", "name, full", "age"]


def test_bom() -> None:
    assert header_of(b"\xef\xbb\xbfid,name\n1,a\n") == ["id", "name"]


def test_latin1() -> None:
    assert header_of("id,café\n1,a\n".encode("latin-1")) == ["id", "café"]


def test_html_by_content_type() -> None:
    assert header_of(b"a,b\n1,2\n", content_type="text/html; charset=utf-8") is None


def test_html_by_first_char() -> None:
    assert header_of(b"<html><body>a,b</body></html>\n") is None


def test_single_column() -> None:
    assert header_of(b"id\n1\n2\n") is None


def test_binary() -> None:
    assert header_of(b"a,b\x00\x01,c\n1,2,3\n") is None


def test_unknown_format() -> None:
    assert header_of(b"a,b\n", "xlsx") is None


def test_server_error() -> None:
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(404)))
    assert read_header(client, "https://example.org/f", "csv") is None


def test_ignored_range_reads_only_the_header() -> None:
    body = b"a,b,c\n" + b"1,2,3\n" * 100_000
    assert header_of(body, honor_range=False) == ["a", "b", "c"]


def test_line_longer_than_the_read_is_not_a_header() -> None:
    assert header_of(b"a," * 40_000 + b"\n", honor_range=False) is None


def test_every_column_name_is_returned_so_the_count_is_exact() -> None:
    names = [f"c{i}" for i in range(MAX_COLUMNS_SENT + 50)]
    assert header_of((",".join(names) + "\n1\n").encode()) == names


@pytest.mark.parametrize(
    "line",
    [
        b"39, State-gov, 77516, Bachelors\n",  # a data row: numbers
        b"x,2021-03-04,y\n",  # a date
        b"a,,b\n",  # a blank field
        b"male,female,male\n",  # a repeat
        b"1.5e3,label\n",
        b"12%,share\n",
    ],
)
def test_a_first_line_that_reads_like_data_is_not_a_header(line: bytes) -> None:
    assert header_of(line + b"more,rows\n") is None


@pytest.mark.parametrize("body", [b"a,b", b"a,b\n"])
def test_header_without_rows(body: bytes) -> None:
    assert header_of(body) == ["a", "b"]
