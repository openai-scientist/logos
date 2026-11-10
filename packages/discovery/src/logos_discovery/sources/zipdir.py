"""Read the contents of a remote zip file without downloading it.

The central directory is read by ranged requests from the end of the file. The rule for what a
zip may hold mirrors the Platform's (`management/datasets/table_inspection.py`: `inspect_zip`,
`zip_data_member`, `_is_junk`): at most 20 members, no encrypted member, no path that leaves
the folder, a total unpacked size within 20 times the upload limit, and a data member (the
largest csv, tsv, sav, zsav or dta that is not a macOS or hidden file) within 1.5 GB.
"""

import struct
import zlib
from dataclasses import dataclass
from pathlib import PurePosixPath

import httpx

from logos_discovery.sources.base import TIMEOUT
from logos_discovery.sources.header import HEADER_BYTES, parse_header, refuse

__all__ = ["ZipListing", "ZipUnreadable", "read_member_header", "read_zip"]

MAX_ZIP_MEMBERS = 20
ZIP_SIZE_FACTOR = 20
MAX_ZIP_MEMBER_BYTES = 1_500_000_000
ZIP_DATA_EXTENSIONS = (".csv", ".tsv", ".sav", ".zsav", ".dta")

_TAIL = 65536
_MAX_DIRECTORY = 1_048_576
_LOCAL_SLACK = 4096
_EOCD = struct.Struct("<4s4H2LH")
_ENTRY = struct.Struct("<4s6H3L5H2L")
_LOCAL = struct.Struct("<4s5H3L2H")
_EOCD_SIGNATURE = b"PK\x05\x06"
_ZIP64_LOCATOR = b"PK\x06\x07"
_ENTRY_SIGNATURE = b"PK\x01\x02"
_LOCAL_SIGNATURE = b"PK\x03\x04"
_ZIP64_MARK = 0xFFFFFFFF
_STORED = 0
_DEFLATED = 8


class ZipUnreadable(Exception):
    """The zip's listing could not be read (no answer, Range ignored, no size, zip64), so
    nothing is known about what it holds."""


@dataclass(frozen=True)
class ZipListing:
    """The data member of a zip that passes the Platform's rule."""

    member: str
    size: int
    method: int
    offset: int  # of the member's local header in the zip file
    compressed_size: int


def _fetch(client: httpx.Client, url: str, start: int, end: int) -> bytes | None:
    """The bytes `start..end` (inclusive) of the file, or None when Range is ignored.

    Raises ``FileRefused`` when the repository refuses an anonymous request.
    """
    try:
        with client.stream(
            "GET",
            url,
            headers={"Range": f"bytes={start}-{end}"},
            timeout=TIMEOUT,
            follow_redirects=True,
        ) as response:
            refuse(response)
            if response.status_code != 206:
                return None
            buffer = bytearray()
            for chunk in response.iter_bytes():
                buffer += chunk
                if len(buffer) > end - start + 1:
                    return None
            return bytes(buffer)
    except httpx.HTTPError:
        return None


def _unsafe_name(name: str) -> bool:
    path = PurePosixPath(name.replace("\\", "/"))
    return path.is_absolute() or ".." in path.parts or (len(name) > 1 and name[1] == ":")


def _is_junk(name: str) -> bool:
    path = PurePosixPath(name.replace("\\", "/"))
    return "__MACOSX" in path.parts[:-1] or path.name.startswith(".")


def _parse_directory(data: bytes, count: int) -> list[tuple[str, int, int, int, int, int]] | None:
    """(name, flags, method, compressed, size, offset) of each entry, or None when malformed."""
    entries = []
    position = 0
    for _ in range(count):
        if position + _ENTRY.size > len(data):
            return None
        (signature, _, _, flags, method, _, _, _, compressed, size, name_length, extra_length,
         comment_length, _, _, _, offset) = _ENTRY.unpack_from(data, position)  # fmt: skip
        if signature != _ENTRY_SIGNATURE or _ZIP64_MARK in (compressed, size, offset):
            return None
        start = position + _ENTRY.size
        raw = data[start : start + name_length]
        if len(raw) < name_length:
            return None
        name = raw.decode("utf-8" if flags & 0x800 else "cp437", errors="replace")
        entries.append((name, flags, method, compressed, size, offset))
        position = start + name_length + extra_length + comment_length
    return entries


def read_zip(
    client: httpx.Client, url: str, size_bytes: int | None, max_bytes: int
) -> ZipListing | None:
    """The data member of a remote zip file, or None when the zip breaks the Platform's rule.

    `max_bytes` is the upload limit. Raises ``ZipUnreadable`` when the listing cannot be read:
    the size is unknown, the server does not answer a ranged request, or the zip is a zip64.
    """
    if not size_bytes:
        raise ZipUnreadable("the size of the zip is unknown")
    if size_bytes < _EOCD.size:
        return None
    tail_start = max(0, size_bytes - _TAIL)
    tail = _fetch(client, url, tail_start, size_bytes - 1)
    if tail is None:
        raise ZipUnreadable("no answer to a ranged request")
    at = tail.rfind(_EOCD_SIGNATURE)
    if at < 0 or at + _EOCD.size > len(tail):
        return None
    if _ZIP64_LOCATOR in tail[max(0, at - 20) : at]:
        raise ZipUnreadable("a zip64 file")
    _, disk, directory_disk, _, total, directory_size, directory_offset, _ = _EOCD.unpack_from(
        tail, at
    )
    if _ZIP64_MARK in (directory_size, directory_offset):
        raise ZipUnreadable("a zip64 file")
    if disk or directory_disk:
        return None
    if total == 0xFFFF or total == 0 or total > MAX_ZIP_MEMBERS:
        return None
    if directory_size > _MAX_DIRECTORY or directory_offset + directory_size > size_bytes:
        return None
    if directory_offset >= tail_start:
        directory = tail[
            directory_offset - tail_start : directory_offset - tail_start + directory_size
        ]
    else:
        directory = _fetch(client, url, directory_offset, directory_offset + directory_size - 1)
    if directory is None:
        raise ZipUnreadable("no answer to a ranged request")
    entries = _parse_directory(directory, total)
    if entries is None:
        return None
    if any(flags & 0x1 for _, flags, *_ in entries):
        return None
    if any(_unsafe_name(name) for name, *_ in entries):
        return None
    if sum(size for *_, size, _ in entries) > max_bytes * ZIP_SIZE_FACTOR:
        return None
    candidates = [
        entry
        for entry in entries
        if not entry[0].endswith("/")
        and PurePosixPath(entry[0]).suffix.lower() in ZIP_DATA_EXTENSIONS
        and not _is_junk(entry[0])
    ]
    if not candidates:
        return None
    name, _, method, compressed, size, offset = max(candidates, key=lambda entry: entry[4])
    if size > MAX_ZIP_MEMBER_BYTES or method not in (_STORED, _DEFLATED):
        return None
    return ZipListing(
        member=name, size=size, method=method, offset=offset, compressed_size=compressed
    )


def read_member_header(
    client: httpx.Client, url: str, listing: ZipListing, fmt: str
) -> list[str] | None:
    """The column names of a csv or tsv member of a remote zip, or None when unreadable."""
    if fmt not in ("csv", "tsv"):
        return None
    wanted = _LOCAL.size + _LOCAL_SLACK + HEADER_BYTES
    data = _fetch(client, url, listing.offset, listing.offset + wanted - 1)
    if data is None or len(data) < _LOCAL.size:
        return None
    fields = _LOCAL.unpack_from(data, 0)
    if fields[0] != _LOCAL_SIGNATURE:
        return None
    start = _LOCAL.size + fields[-2] + fields[-1]
    if start > _LOCAL.size + _LOCAL_SLACK:
        return None
    chunk = data[start : start + HEADER_BYTES]
    if listing.method == _DEFLATED:
        try:
            chunk = zlib.decompressobj(-15).decompress(chunk, HEADER_BYTES)
        except zlib.error:
            return None
    return parse_header(chunk, fmt)
