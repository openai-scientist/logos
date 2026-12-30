"""What any stage reads of a data Workspace's record: the latest version of a lineage, the data's
context, the roles of its columns, and whether a quote is in a document.

The data Workspace writes these objects; another stage reads them through this module, never
through the data Workspace's core, so a stage that reads the data depends on the shared data core
only."""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from typing import Any

from logos_data.objects import (
    ColumnMeaning,
    Constraint,
    DataContext,
    DatasetVersion,
    Look,
    Seal,
    Stored,
)
from logos_data.record import StudyRecord

#: The prefix of an agent's name in ``by``: what no person settled.
AGENT = "agent:"
#: The ``seal`` of a ``Look`` taken with no seal decided (the seal was skipped, not yet made).
UNSEALED = "unsealed"


@dataclass
class Sealing:
    """What a data Workspace's record says about its seal and its looks at the outcome."""

    seal: Seal | None
    looks: list[Look]
    looks_before_seal: list[Look]

    @property
    def held_out(self) -> bool:
        return self.seal is not None and self.seal.method != "none"

    @property
    def late(self) -> bool:
        """A part was held out after the outcome was looked at: it is no longer unseen."""
        return self.held_out and bool(self.looks_before_seal)

    @property
    def rows_seen(self) -> int:
        """The most rows one look before the seal read of the outcome (the ledger keeps each
        look's count, not which rows: several looks may have read more rows together)."""
        return max((look.rows_read for look in self.looks_before_seal), default=0)

    @property
    def claim_level(self) -> str:
        return "confirmatory" if self.held_out and not self.late else "exploratory"


def sealing(items: list[Stored], version: DatasetVersion | None = None) -> Sealing:
    """The seal of the data ``version`` read (by default the latest of ``items``, the record in
    order) and the looks that came before it, with no seal or under the seal of another version (its
    rows may be the same ones). It is the first seal of that content not replaced (a seal is
    changed only before any look, ``logos_dataset.study.check``): the one whose part the gate
    keeps and a publication hands on, so every reader of the seal (facts, gate, publication)
    reads the same."""
    seals = [i for i in items if isinstance(i, Seal)]
    looks = [i for i in items if isinstance(i, Look)]
    # a seal changed before any look replaces the one it is based on
    replaced = {b for s in seals for b in s.based_on}
    seals = [s for s in seals if s.id not in replaced]
    version = version or next((i for i in reversed(items) if isinstance(i, DatasetVersion)), None)
    if version is not None:
        # the same rows in another order keep their seal: the check that found it so says it
        said = [c for c in items if isinstance(c, Constraint) and version.id in c.based_on]
        kept = {i for c in said for i in c.based_on}
        seals = [s for s in seals if s.id in kept or s.raw_sha256 == version.raw_sha256
                 or s.tier1_sha256 == version.tier1_sha256]  # fmt: skip
    seal = seals[0] if seals else None
    before: list[Look] = []
    if seal is not None:
        position = items.index(seal)
        others = {i.id for i in items if isinstance(i, Seal) and i.id != seal.id}
        before = [i for i in items[:position]
                  if isinstance(i, Look) and i.seal in {UNSEALED, *others}]  # fmt: skip
    return Sealing(seal, looks, before)


#: typographic dashes, minus and quote marks read as the ones on a keyboard: a source that
#: prints "non\u2010OA" is quoted word for word by "non-OA"
_TYPED = str.maketrans(
    {**dict.fromkeys("\u2010\u2011\u2012\u2013\u2014\u2015\u2212", "-"),
     **dict.fromkeys("\u2018\u2019\u201a\u201b\u2032", "'"),
     **dict.fromkeys("\u201c\u201d\u201e\u201f\u2033", '"')}
)  # fmt: skip


def normal(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).translate(_TYPED).casefold().split())


def quoted(quote: str | None, document: str) -> bool:
    """Whether a quote is in a document: after Unicode NFC, typographic dashes and quote marks
    read as typed ones, case folding and collapsing whitespace, the quote must be a part of the
    document's text, word for word. Nothing looser: a paraphrase is no quote."""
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


def date_orders_of(record: StudyRecord, version_id: str) -> dict[str, bool]:
    """Whether the day comes first in the dates of each column whose latest meaning says it."""
    latest = latest_meanings(record, version_id)
    return {c: m.day_first for c, m in latest.items() if m.day_first is not None}


def confirmed_roles(record: StudyRecord, version_id: str) -> dict[str, str]:
    """The roles someone confirmed, as they stand now."""
    latest = latest_meanings(record, version_id)
    return {c: m.role for c, m in latest.items() if m.confirmed_by}
