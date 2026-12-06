"""The admin's choices about writing-bank journals and research contexts, beside the bank's own
content.

A journal is offered only once an admin enables it. A context counts as enabled until an admin
turns it off, but a context of a disabled journal is offered to no one. One enabled context of an
enabled journal may be the default; turning either off clears it.
"""

import asyncio
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from management.core.errors import APIError
from management.identity.models import User
from management.research.models import WritingBankContext, WritingBankJournal
from management.research.writing_bank.client import (
    JOURNALS_PATH,
    BankRead,
    WritingBankClient,
    journal_path,
    not_configured,
    not_found,
)


@dataclass(slots=True)
class Choices:
    journals: dict[str, WritingBankJournal]
    contexts: dict[tuple[str, str], WritingBankContext]
    #: Who made a choice, by user id: their display name, else their email.
    names: dict[UUID, str]

    @property
    def default(self) -> tuple[str, str] | None:
        for key, row in self.contexts.items():
            if row.is_default:
                return key
        return None

    def journal_enabled(self, journal_id: str) -> bool:
        row = self.journals.get(journal_id)
        return bool(row and row.enabled)

    def context_enabled(self, journal_id: str, context_id: str) -> bool:
        row = self.contexts.get((journal_id, context_id))
        return True if row is None or row.enabled is None else row.enabled

    def _who(self, row) -> dict[str, Any]:
        if row is None:
            return {"updated_at": None, "updated_by": None}
        return {"updated_at": row.updated_at, "updated_by": self.names.get(row.updated_by_user_id)}

    def journal_settings(
        self, journal_id: str, context_ids: list[str] | None, listed_contexts: int
    ) -> dict[str, Any]:
        if context_ids is None:
            # The journal's contexts could not be read: count from the bank's summary.
            turned_off = sum(
                1
                for (journal, _), row in self.contexts.items()
                if journal == journal_id and row.enabled is False
            )
            enabled_contexts = max(listed_contexts - turned_off, 0)
        else:
            enabled_contexts = sum(self.context_enabled(journal_id, c) for c in context_ids)
        default = self.default
        return {
            "enabled": self.journal_enabled(journal_id),
            # Contexts whose own switch is on, offered once the journal is enabled.
            "enabled_contexts": enabled_contexts,
            "is_default": default is not None and default[0] == journal_id,
            **self._who(self.journals.get(journal_id)),
        }

    def context_settings(self, journal_id: str, context_id: str) -> dict[str, Any]:
        row = self.contexts.get((journal_id, context_id))
        return {
            "enabled": self.context_enabled(journal_id, context_id),
            "explicit": row is not None and row.enabled is not None,
            "is_default": bool(row and row.is_default),
            **self._who(row),
        }

    def default_view(self) -> dict[str, str] | None:
        default = self.default
        return {"journal_id": default[0], "context_id": default[1]} if default else None


async def load_choices(db: AsyncSession) -> Choices:
    journals = {row.journal_id: row for row in await db.scalars(select(WritingBankJournal))}
    contexts = {
        (row.journal_id, row.context_id): row
        for row in await db.scalars(select(WritingBankContext))
    }
    ids = {
        row.updated_by_user_id
        for row in [*journals.values(), *contexts.values()]
        if row.updated_by_user_id
    }
    names = (
        {
            user.id: user.display_name or user.email
            for user in await db.scalars(select(User).where(User.id.in_(ids)))
        }
        if ids
        else {}
    )
    return Choices(journals, contexts, names)


def context_ids(read: BankRead) -> list[str]:
    return [context["id"] for context in read.body.get("contexts", [])]


async def _known_context_ids(bank: WritingBankClient, journal_id: str) -> list[str] | None:
    try:
        return context_ids(await bank.read(journal_path(journal_id)))
    except APIError:
        return None


async def journal_rows(
    bank: WritingBankClient, choices: Choices, items: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Each journal summary with the admin's settings. Contexts are counted from each journal's
    own list, read once per release."""
    ids = await asyncio.gather(*(_known_context_ids(bank, item["id"]) for item in items))
    return [
        {**item, "settings": choices.journal_settings(item["id"], found, item.get("contexts", 0))}
        for item, found in zip(items, ids, strict=True)
    ]


async def status(bank: WritingBankClient, db: AsyncSession, *, force: bool = False):
    choices = await load_choices(db)
    counts = {"journals": 0, "enabled_journals": 0, "enabled_contexts": 0}
    error: APIError | None = None if bank.configured else not_configured()
    stale = False
    if error is None:
        try:
            await bank.release(force=force)
            listing = await bank.read(JOURNALS_PATH)
            stale = listing.stale
            rows = await journal_rows(bank, choices, listing.body.get("items", []))
            counts = {
                "journals": len(rows),
                "enabled_journals": sum(row["settings"]["enabled"] for row in rows),
                # Only contexts users are offered: those of enabled journals.
                "enabled_contexts": sum(
                    row["settings"]["enabled_contexts"]
                    for row in rows
                    if row["settings"]["enabled"]
                ),
            }
        except APIError as exc:
            error = exc
    if error is None and stale:
        error = bank.error
    return {
        "configured": bank.configured,
        "reachable": bank.configured and error is None,
        "base_url": bank.base_url,
        "release": bank.known_release,
        "checked_at": bank.checked_at,
        "error": error.message if error else None,
        "error_code": error.code if error else None,
        "stale": stale or bank.stale,
        "counts": counts,
        "default": choices.default_view(),
    }


async def _locked[M](db: AsyncSession, model: type[M], key, **new) -> M:
    row = await db.get(model, key, with_for_update=True)
    if row is None:
        row = model(**new)
        db.add(row)
    return row


async def set_journal(db: AsyncSession, journal_id: str, enabled: bool, user_id: UUID) -> bool:
    """Store the journal switch. True when this cleared the default."""
    row = await _locked(db, WritingBankJournal, journal_id, journal_id=journal_id)
    row.enabled, row.updated_by_user_id = enabled, user_id
    cleared = False
    if not enabled:
        result = await db.execute(
            update(WritingBankContext)
            .where(WritingBankContext.journal_id == journal_id, WritingBankContext.is_default)
            .values(is_default=False)
        )
        cleared = result.rowcount > 0
    await db.flush()
    return cleared


async def set_context(
    db: AsyncSession, journal_id: str, context_id: str, enabled: bool, user_id: UUID
) -> bool:
    """Store the context switch. True when this cleared the default."""
    row = await _locked(
        db,
        WritingBankContext,
        (journal_id, context_id),
        journal_id=journal_id,
        context_id=context_id,
        is_default=False,
    )
    cleared = not enabled and row.is_default
    row.enabled, row.updated_by_user_id = enabled, user_id
    if cleared:
        row.is_default = False
    await db.flush()
    return cleared


async def set_default(
    bank: WritingBankClient,
    db: AsyncSession,
    journal_id: str | None,
    context_id: str | None,
    user_id: UUID,
) -> None:
    if journal_id is not None and context_id is not None:
        read = await bank.read(journal_path(journal_id))
        if context_id not in context_ids(read):
            raise not_found()
        choices = await load_choices(db)
        if not (
            choices.journal_enabled(journal_id) and choices.context_enabled(journal_id, context_id)
        ):
            raise APIError(
                409,
                "WRITING_BANK_NOT_ENABLED",
                "Only an enabled research context of an enabled journal can be the default. "
                "Enable both first.",
            )
    await db.execute(
        update(WritingBankContext).where(WritingBankContext.is_default).values(is_default=False)
    )
    await db.flush()
    if journal_id is None or context_id is None:
        return
    row = await _locked(
        db,
        WritingBankContext,
        (journal_id, context_id),
        journal_id=journal_id,
        context_id=context_id,
    )
    row.is_default, row.updated_by_user_id = True, user_id
    await db.flush()
