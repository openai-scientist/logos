"""What any stage reads of a data Workspace's record: the latest version of a lineage, the data's
context, the roles of its columns, and whether a quote is in a document.

The data Workspace writes these objects; another stage reads them through this module, never
through the data Workspace's core, so a stage that reads the data depends on the shared data core
only."""

from __future__ import annotations

import unicodedata
from typing import Any

from logos_data.objects import ColumnMeaning, DataContext
from logos_data.record import StudyRecord

#: The prefix of an agent's name in ``by``: what no person settled.
AGENT = "agent:"


def normal(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def quoted(quote: str | None, document: str) -> bool:
    """Whether a quote is in a document: after Unicode NFC, case folding and collapsing
    whitespace, the quote must be a part of the document's text, word for word. Nothing looser:
    a paraphrase is no quote."""
    found = normal(quote or "")
    return bool(found) and found in normal(document)


def current(items: list[Any]) -> list[Any]:
    """The latest version of each lineage: the items no other item is based on."""
    replaced = {i for item in items for i in item.based_on}
    return [item for item in items if item.id not in replaced]


def _earlier(item: Any, by_id: dict[str, Any]) -> Any | None:
    """The version item replaces, if any: a new version carries the ``based_on`` of the one
    it replaces, then that one's id, and is one version further. An item only cited is none."""
    for k in range(len(item.based_on) - 1, -1, -1):
        earlier = by_id.get(item.based_on[k])
        if (
            earlier is not None
            and earlier.version == item.version - 1
            and list(earlier.based_on) == list(item.based_on[:k])
        ):
            return earlier
    return None


def latest(items: list[Any]) -> list[Any]:
    """The latest version of each lineage when items also cite one another as evidence."""
    by_id = {item.id: item for item in items}
    replaced = {getattr(_earlier(item, by_id), "id", None) for item in items}
    return [item for item in items if item.id not in replaced]


def lineage(item: Any, items: list[Any]) -> set[str]:
    """The ids of item and of every version it replaces."""
    by_id = {i.id: i for i in items}
    ids: set[str] = set()
    while item is not None and item.id not in ids:
        ids.add(item.id)
        item = _earlier(item, by_id)
    return ids


def context_of(record: StudyRecord) -> DataContext | None:
    """The latest version of the record's context, or None."""
    found = list(record.items(DataContext))
    return found[-1] if found else None  # type: ignore[return-value]


def latest_meanings(record: StudyRecord, version_id: str) -> dict[str, ColumnMeaning]:
    """The latest meaning of each column of the data version, by column."""
    own = [m for m in record.items(ColumnMeaning) if version_id in m.based_on]
    latest: dict[str, ColumnMeaning] = {}
    for m in current(own):
        latest[m.column] = m  # type: ignore[attr-defined,assignment]
    return latest


def roles_of(record: StudyRecord, version_id: str) -> dict[str, str]:
    """The role each column of the data version holds now: that of its latest meaning."""
    return {c: m.role for c, m in latest_meanings(record, version_id).items()}


def confirmed_roles(record: StudyRecord, version_id: str) -> dict[str, str]:
    """The roles someone confirmed, as they stand now."""
    latest = latest_meanings(record, version_id)
    return {c: m.role for c, m in latest.items() if m.confirmed_by}
