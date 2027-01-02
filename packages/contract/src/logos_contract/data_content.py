"""The content hash of a delimited text table: the same data saved another way hashes the same.

The hash stands next to the sha256 of the file bytes. The bytes change when a file is saved again
(rows in another order, CRLF line ends, another encoding); the content hash does not. Runs that
tested a claim on the same data are counted by this hash, so its normalisation is fixed:

- The bytes are decoded as UTF-8 (a BOM is dropped), as UTF-16 when a UTF-16 BOM leads, and as
  Latin-1 when they are not valid UTF-8. Only the decoded text is hashed, never the encoding.
- The text is read as CSV (comma) or TSV (tab, for a name ending in ``.tsv``). Quoting and line
  ends (LF, CRLF, CR) do not reach the hash. A line with no cell is dropped.
- A cell is its text, kept exactly: no trimming, no case change, no number parsing. ``1`` and
  ``1.0`` are different values. A short row is padded with empty cells to the header width.
- The columns are ordered by header name, then by the sorted cells of the column (so equal
  headers still have one order). The rows are then sorted. Order of rows and of columns never
  matters; the multiset of rows and the header names do.
- The digest is the sha256 of the JSON of ``[headers, rows]`` in that order, as lowercase hex.

A format that is not delimited text (workbook, archive, statistical file, parquet) has no content
hash: ``content_sha256`` returns None.
"""

import codecs
import csv
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
from typing import IO

__all__ = ["content_sha256", "content_sha256_of_stream"]

_DELIMITERS = {".csv": ",", ".tsv": "\t"}


def _decode(raw: bytes) -> str:
    if raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return raw.decode("utf-16")
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("latin-1")


def content_sha256_of_stream(handle: IO[bytes], filename: str) -> str | None:
    """The content hash of the table in ``handle`` named ``filename``; None for a format that is
    not delimited text, or text with no header line."""
    ext = PurePosixPath(filename.replace("\\", "/")).suffix.lower()
    delimiter = _DELIMITERS.get(ext)
    if delimiter is None:
        return None
    text = _decode(handle.read())
    csv.field_size_limit(2**31 - 1)
    lines = [row for row in csv.reader(io.StringIO(text, newline=""), delimiter=delimiter) if row]
    if not lines:
        return None
    header, rows = lines[0], lines[1:]
    width = len(header)
    rows = [row + [""] * (width - len(row)) for row in rows]
    order = sorted(range(width), key=lambda i: (header[i], sorted(row[i] for row in rows)))
    body = sorted([row[i] for i in order] + row[width:] for row in rows)
    canonical = json.dumps([[header[i] for i in order], body], ensure_ascii=False)
    return hashlib.sha256(canonical.encode()).hexdigest()


def content_sha256(path: Path, filename: str) -> str | None:
    """``content_sha256_of_stream`` for the file at ``path``."""
    with path.open("rb") as handle:
        return content_sha256_of_stream(handle, filename)
