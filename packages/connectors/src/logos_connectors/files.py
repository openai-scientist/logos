"""What a file is, read from its name and from what the source says about it.

These answers are the same wherever the file came from: a repository record, a researcher's
upload, a node's own disk. They are pure functions over text, so they sit on the core and the
callers that read repositories share one set of them instead of each growing its own.

Nothing here reaches the network and nothing here decides policy. Whether a format is allowed is
the caller's rule; this only says which format the file is.
"""

import re
from pathlib import PurePosixPath
from urllib.parse import unquote, urlparse

__all__ = [
    "OPEN_FORMATS",
    "ZIP",
    "file_format",
    "named_with_format",
    "published_digests",
]

#: Tabular formats a dataset may arrive in.
OPEN_FORMATS = frozenset({"csv", "tsv", "xlsx", "sav", "zsav", "dta"})
#: A zip is usable only once its listing shows one of the formats above.
ZIP = "zip"

_DECLARED = {
    "csv": "csv",
    "text/csv": "csv",
    "application/csv": "csv",
    "tsv": "tsv",
    "tab": "tsv",
    "text/tab-separated-values": "tsv",
    "text/tsv": "tsv",
    "xlsx": "xlsx",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": "xlsx",
    "sav": "sav",
    "application/x-spss-sav": "sav",
    "application/x-spss-portable": "sav",
    "zsav": "zsav",
    "dta": "dta",
    "application/x-stata": "dta",
    "application/x-stata-dta": "dta",
    "application/x-stata-13": "dta",
    "application/x-stata-14": "dta",
    "application/x-stata-15": "dta",
}
_EXTENSIONS = {"csv": "csv", "tsv": "tsv", "tab": "tsv", "xlsx": "xlsx", "sav": "sav",
               "zsav": "zsav", "dta": "dta"}  # fmt: skip
_ARCHIVES = frozenset({"zip", "gz", "bz2", "xz", "7z", "tar", "rar", "tgz"})
_HEX = re.compile(r"[0-9a-f]+")


def file_format(filename: str | None = None, declared: str | None = None) -> str | None:
    """The tabular format of a file, from its declared format or MIME type, then its extension.

    Return ``ZIP`` for a zip file, whatever the source declares for it, and None for any other
    archive or a format outside OPEN_FORMATS.
    """
    suffix = ""
    if filename:
        suffix = PurePosixPath(unquote(urlparse(filename).path or filename)).suffix.lower()
        suffix = suffix.lstrip(".")
        if suffix == ZIP:
            return ZIP
        if suffix in _ARCHIVES:
            return None
    if declared:
        found = _DECLARED.get(declared.strip().lower().split(";")[0])
        if found:
            return found
    return _EXTENSIONS.get(suffix)


def named_with_format(filename: str, fmt: str, fallback: str) -> str:
    """A filename that ends in ``fmt``; a later reader picks its reader from the extension."""
    name = unquote(PurePosixPath(urlparse(filename).path or filename).name)
    path = PurePosixPath(name)
    if path.suffix.lower() == f".{fmt}":
        return name
    return f"{path.stem or fallback}.{fmt}"


def published_digests(
    value: object, algorithm: str | None = None
) -> tuple[str | None, str | None]:
    """The sha256 and md5 a source publishes for a file, as a pair of lower-case hex digests.

    Sources state a digest in whichever shape their API grew into: ``"md5:<hex>"``, a bare hex
    string with the algorithm in a neighbouring field, or an object carrying both. All three
    arrive here and leave as the same pair, so a caller compares digests rather than parsing
    formats. Anything unrecognised yields no digest: a wrong digest would refuse a good file,
    which is worse than not checking.
    """
    if isinstance(value, dict):
        algorithm = str(value.get("type") or value.get("algorithm") or algorithm or "")
        value = value.get("value") or value.get("hash")
    if not isinstance(value, str):
        return None, None
    text = value.strip().lower()
    name = algorithm
    if ":" in text:
        name, _, text = text.partition(":")
    text = text.strip()
    if not _HEX.fullmatch(text):
        return None, None
    name = (name or "").strip().lower().replace("-", "")
    if name in ("sha256", "sha2256") or (not name and len(text) == 64):
        return (text, None) if len(text) == 64 else (None, None)
    if name == "md5" or (not name and len(text) == 32):
        return (None, text) if len(text) == 32 else (None, None)
    return None, None
