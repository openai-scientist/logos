"""The plain names a figure of the package uses for a column and for a level of a column, in the
run's language, taken from the dataset dictionary and never made up: a column the dictionary does
not describe keeps its own name, and so does a level that is not a yes or a no."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

from logos_execution.report_words import say

#: The most characters of a column's description a label keeps before it is cut at a word.
_LABEL_CHARS = 52
_CLAUSE_END = re.compile(r"[,;:.(]")
#: How a dictionary description of a yes or no column begins, which a label leaves out.
_QUESTION = re.compile(r"^(?:có hay không(?: có)?|whether(?: or not)?|whether or not)\s+", re.I)
_YES_NO = ("yes", "no")


class PlainNames:
    """The label of a column (its description's first clause, then the column name) and the word
    of a level (a yes or a no of a column that has only those, in the run's language)."""

    def __init__(
        self,
        dictionary: Sequence[Mapping[str, Any]],
        levels: Mapping[str, Sequence[str]] | None = None,
        lang: str = "en",
    ) -> None:
        self.entries = {str(d.get("column")): d for d in dictionary}
        self.levels = {k: [str(v).lower() for v in vs] for k, vs in (levels or {}).items()}
        self.lang = lang

    def know(self, name: str, levels: Sequence[object]) -> None:
        """Record the levels the rows of the package show for column ``name``."""
        seen = {str(v).lower() for v in levels} | set(self.levels.get(name, []))
        self.levels[name] = sorted(seen)

    def column(self, name: str) -> str:
        """``"<what it is> (<name>)"`` from the dictionary's description of ``name``; the name
        alone when there is no description."""
        meaning = str((self.entries.get(name) or {}).get("meaning") or "").strip()
        clause = _QUESTION.sub("", _CLAUSE_END.split(meaning, maxsplit=1)[0].strip())
        if not clause:
            return name
        if len(clause) > _LABEL_CHARS:
            clause = clause[:_LABEL_CHARS].rsplit(" ", 1)[0] + "…"
        return f"{clause[0].upper()}{clause[1:]} ({name})"

    def level(self, name: str, level: object) -> str:
        """The word of ``level`` of ``name``: yes and no in the run's language when the column
        holds only those, else the level as it is."""
        text = str(level)
        found = self.levels.get(name)
        if found and set(found) <= set(_YES_NO) and text.lower() in _YES_NO:
            return say(f"figure_{text.lower()}", self.lang)
        return text
