"""Column names from the first line of a csv or tsv file, read by a ranged request.

Only the header line is kept. Every other byte is dropped as soon as it is read: never stored,
never logged, never returned.
"""

import csv
import re

import httpx

from logos_discovery.sources.base import TIMEOUT

__all__ = [
    "HEADER_BYTES",
    "REFUSED",
    "FileRefused",
    "parse_header",
    "probe",
    "read_header",
    "refuse",
]

#: Most bytes read from a file to find its header line.
HEADER_BYTES = 65536

_BOM = b"\xef\xbb\xbf"
#: A number (sign, digits, separators, decimal point, exponent, percent) or a date or time.
_VALUE = re.compile(
    r"[-+]?[\d.,]*\d[\d.,]*(?:[eE][-+]?\d+)?%?|\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}(?:[ T][\d:.]+)?"
)

#: Statuses with which a repository refuses an anonymous download: a login, a registration or a
#: form (a Dataverse guestbook answers 400) stands between the reader and the file.
REFUSED = frozenset({400, 401, 403})


class FileRefused(Exception):
    """The repository refused an anonymous request for the file."""


def refuse(response: httpx.Response) -> None:
    if response.status_code in REFUSED:
        raise FileRefused(response.status_code)


def probe(client: httpx.Client, url: str) -> None:
    """Ask for the first byte of a file; raise ``FileRefused`` when the repository refuses it.

    A transport error or any other status says nothing about access and is ignored.
    """
    try:
        with client.stream(
            "GET", url, headers={"Range": "bytes=0-0"}, timeout=TIMEOUT, follow_redirects=True
        ) as response:
            refuse(response)
    except httpx.HTTPError:
        return


def parse_header(data: bytes, fmt: str) -> list[str] | None:
    """The column names in the first line of `data`, or None when it is not a table header.

    `data` may hold more than the header; the rest is ignored. A header of fewer than two
    fields, binary content or an HTML page gives None, and so does a first line that reads like
    data rather than names (see ``_names_only``): a file without a header row must never pass
    its first row off as column names.
    """
    if fmt not in ("csv", "tsv"):
        return None
    if data.startswith(_BOM):
        data = data[len(_BOM) :]
    end = data.find(b"\n")
    if end < 0 and len(data) >= HEADER_BYTES:
        return None  # a first line longer than the read: it is cut, so it is not a header
    line = data if end < 0 else data[:end]
    if b"\x00" in line or line.lstrip().startswith(b"<"):
        return None
    try:
        text = line.decode("utf-8")
    except UnicodeDecodeError:
        text = line.decode("latin-1")
    text = text.strip("\r")
    delimiters = ("\t",) if fmt == "tsv" else (",", ";")
    best: list[str] = []
    for delimiter in delimiters:
        try:
            fields = next(csv.reader([text], delimiter=delimiter), [])
        except csv.Error:
            continue
        if len(fields) > len(best):
            best = fields
    names = [field.strip().strip("\"'").strip() for field in best]
    if len(names) < 2 or not _names_only(names):
        return None
    return names


def _names_only(fields: list[str]) -> bool:
    """Whether the fields read as column names: none is empty, none is a number or a date, and
    no two are the same. A data row nearly always holds a number, a date, a blank or a repeat."""
    seen: set[str] = set()
    for field in fields:
        key = field.casefold()
        if not field or key in seen or _VALUE.fullmatch(field):
            return False
        seen.add(key)
    return True


def read_header(client: httpx.Client, url: str, fmt: str) -> list[str] | None:
    """The column names of a csv or tsv file, or None when they cannot be read."""
    if fmt not in ("csv", "tsv"):
        return None
    buffer = bytearray()
    try:
        with client.stream(
            "GET",
            url,
            headers={"Range": f"bytes=0-{HEADER_BYTES - 1}"},
            timeout=TIMEOUT,
            follow_redirects=True,
        ) as response:
            refuse(response)
            if response.status_code not in (200, 206):
                return None
            if "text/html" in response.headers.get("content-type", "").lower():
                return None
            for chunk in response.iter_bytes():
                buffer += chunk
                if b"\n" in buffer or len(buffer) >= HEADER_BYTES:
                    break
    except httpx.HTTPError:
        return None
    return parse_header(bytes(buffer[:HEADER_BYTES]), fmt)
