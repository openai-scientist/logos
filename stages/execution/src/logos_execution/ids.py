"""The platform's ids taken out of texts a reader reads.

What a plan, a paper or a person wrote is carried as written. An id the package knows becomes the
short name it has there ("paper 2"); any other id is dropped, as it means nothing outside the
platform. Wording and language are the front end's: the package holds values, keys and sources."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

_ID = re.compile(
    r"\b(?:[a-z_]+-)?(?:[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"
    r"|[0-9a-f]{64}|(?<=-)[0-9a-f]{12,16})\b"
)
#: a run of dropped ids leaves its separators and an empty bracket behind
_EMPTY = re.compile(r"\(\s*[,;/\s]*\)|\[\s*[,;/\s]*\]")
_COMMAS = re.compile(r"(?:\s*[,;]){2,}")


class Reader:
    """Texts as a reader reads them. ``known``: the platform's id to its name in the package."""

    def __init__(self, known: Mapping[str, str] | None = None) -> None:
        self.known = dict(known or {})

    def text(self, value: Any) -> str:
        if value is None:
            return ""
        out = _ID.sub(lambda m: self.known.get(m[0], ""), str(value))
        if out == str(value):
            return out.strip()
        out = _COMMAS.sub(",", _EMPTY.sub("", out))
        out = re.sub(r"\s+([,.;:)])", r"\1", re.sub(r"[ \t]{2,}", " ", out))
        return out.strip(" ,;")

    def names(self, text: str) -> dict[str, str]:
        """The names of the known ids that stand in ``text``."""
        return {i: name for i, name in self.known.items()
                if re.search(rf"(?<![\w-]){re.escape(i)}(?![\w-])", text)}  # fmt: skip

    def texts(self, values: Any) -> list[str]:
        """Each text once, the ones that held nothing but ids left out."""
        return [x for x in dict.fromkeys(self.text(v) for v in values or []) if x]
