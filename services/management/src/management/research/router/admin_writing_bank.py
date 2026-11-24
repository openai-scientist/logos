"""Admin pages for the writing bank: its journals, their research contexts and writing content
as the bank serves them, and which of them the Platform offers to users."""

from typing import Annotated

from fastapi import APIRouter, Depends, Path, Request
from pydantic import BaseModel, ConfigDict, Field, model_validator

from management.access.service import require_platform_admin
from management.audit.service import record_audit
from management.core.responses import ok
from management.core.sessions import Principal, require_active_csrf
from management.db.session import get_db
from management.research.models import WRITING_BANK_ID_LENGTH
from management.research.writing_bank import service
from management.research.writing_bank.client import (
    CHECKS_PATH,
    JOURNALS_PATH,
    WritingBankClient,
    context_path,
    journal_path,
    library_path,
    not_found,
)

router = APIRouter(prefix="/admin/writing-bank", tags=["writing bank"])

# Bank ids look like `jr.ieee-access` and `pt.eswa.empirical`; anything else never reaches it.
ID_PATTERN = rf"^[A-Za-z0-9][A-Za-z0-9._-]{{0,{WRITING_BANK_ID_LENGTH - 1}}}$"
BankId = Annotated[str, Path(pattern=ID_PATTERN)]
# A bank's name in the library, such as `rules` or `phrase-frames`.
CollectionName = Annotated[str, Path(pattern=r"^[a-z][a-z-]{0,39}$")]


class SwitchIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    enabled: bool


class DefaultIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    journal_id: str | None = Field(default=None, pattern=ID_PATTERN)
    context_id: str | None = Field(default=None, pattern=ID_PATTERN)

    @model_validator(mode="after")
    def both_or_neither(self) -> "DefaultIn":
        if (self.journal_id is None) != (self.context_id is None):
            raise ValueError("Give both journal_id and context_id, or neither to clear the default")
        return self


def _bank(request: Request) -> WritingBankClient:
    return request.app.state.writing_bank


def _audit(db, request: Request, principal: Principal, action: str, resource_id: str, **details):
    record_audit(
        db,
        actor_user_id=principal.user.id,
        action=action,
        resource_type="writing_bank",
        resource_id=resource_id,
        request_id=getattr(request.state, "request_id", None),
        details=details,
    )


@router.get("/status")
async def get_status(
    request: Request, principal: Principal = Depends(require_platform_admin), db=Depends(get_db)
):
    return ok(await service.status(_bank(request), db))


@router.post("/refresh", dependencies=[Depends(require_active_csrf)])
async def refresh(
    request: Request, principal: Principal = Depends(require_platform_admin), db=Depends(get_db)
):
    bank = _bank(request)
    # Asked for on purpose: a bank that cannot be read is an error here, not a stale view.
    release, stale = await bank.release(force=True)
    if stale:
        raise bank.error
    _audit(db, request, principal, "writing_bank.refreshed", "release", release=release["release"])
    return ok(await service.status(bank, db))


@router.get("/journals")
async def list_journals(
    request: Request, principal: Principal = Depends(require_platform_admin), db=Depends(get_db)
):
    bank = _bank(request)
    listing = await bank.read(JOURNALS_PATH)
    choices = await service.load_choices(db)
    items = await service.journal_rows(bank, choices, listing.body.get("items", []))
    return ok({"release": listing.release, "stale": listing.stale, "items": items})


@router.get("/journals/{journal_id}")
async def get_journal(
    journal_id: BankId,
    request: Request,
    principal: Principal = Depends(require_platform_admin),
    db=Depends(get_db),
):
    read = await _bank(request).read(journal_path(journal_id))
    choices = await service.load_choices(db)
    contexts = read.body.get("contexts", [])
    journal = read.body.get("journal", {})
    return ok(
        {
            "release": read.release,
            "stale": read.stale,
            "journal": journal,
            "contexts": [
                {**context, "settings": choices.context_settings(journal_id, context["id"])}
                for context in contexts
            ],
            "settings": choices.journal_settings(
                journal_id, service.context_ids(read), len(contexts)
            ),
        }
    )


@router.get("/journals/{journal_id}/contexts/{context_id}")
async def get_context(
    journal_id: BankId,
    context_id: BankId,
    request: Request,
    principal: Principal = Depends(require_platform_admin),
    db=Depends(get_db),
):
    bank = _bank(request)
    read = await bank.read(context_path(journal_id, context_id))
    journal = await bank.read(journal_path(journal_id))
    choices = await service.load_choices(db)
    return ok(
        {
            "release": read.release,
            "stale": read.stale,
            "journal": read.body.get("journal"),
            "context": read.body.get("context"),
            "blueprint": read.body.get("blueprint"),
            # The writing techniques made for its sections; a bank release without them gives none.
            "techniques": read.body.get("techniques") or [],
            # How many of the release's research contexts give each card (older banks: none).
            "usage": read.body.get("usage"),
            "settings": choices.context_settings(journal_id, context_id),
            "journal_settings": choices.journal_settings(
                journal_id, service.context_ids(journal), len(service.context_ids(journal))
            ),
        }
    )


@router.get("/checks")
async def get_checks(request: Request, principal: Principal = Depends(require_platform_admin)):
    """The kinds of convergence check the bank holds a writing plan to, each with its severity."""
    read = await _bank(request).read(CHECKS_PATH)
    return ok({"release": read.release, "stale": read.stale, "items": read.body.get("items", [])})


@router.get("/library")
async def get_library(request: Request, principal: Principal = Depends(require_platform_admin)):
    read = await _bank(request).read(library_path())
    return ok({"release": read.release, "stale": read.stale, "items": read.body.get("items", [])})


@router.get("/library/{collection}")
async def get_library_bank(
    collection: CollectionName,
    request: Request,
    principal: Principal = Depends(require_platform_admin),
):
    read = await _bank(request).read(library_path(collection))
    return ok(
        {
            "release": read.release,
            "stale": read.stale,
            "collection": collection,
            "items": read.body.get("items", []),
        }
    )


@router.get("/library/{collection}/{entry_id}")
async def get_library_entry(
    collection: CollectionName,
    entry_id: BankId,
    request: Request,
    principal: Principal = Depends(require_platform_admin),
):
    """One bank entry in full, with every link the bank's knowledge graph gives it."""
    read = await _bank(request).read(library_path(collection, entry_id))
    return ok(
        {
            "release": read.release,
            "stale": read.stale,
            "collection": collection,
            "entry": read.body.get("entry"),
            "links": read.body.get("links", []),
        }
    )


@router.put("/journals/{journal_id}/settings", dependencies=[Depends(require_active_csrf)])
async def put_journal_settings(
    journal_id: BankId,
    body: SwitchIn,
    request: Request,
    principal: Principal = Depends(require_platform_admin),
    db=Depends(get_db),
):
    read = await _bank(request).read(journal_path(journal_id))
    cleared = await service.set_journal(db, journal_id, body.enabled, principal.user.id)
    _audit(
        db,
        request,
        principal,
        "writing_bank.journal_updated",
        journal_id,
        enabled=body.enabled,
        default_cleared=cleared,
    )
    await db.flush()
    choices = await service.load_choices(db)
    ids = service.context_ids(read)
    return ok(choices.journal_settings(journal_id, ids, len(ids)))


@router.put(
    "/journals/{journal_id}/contexts/{context_id}/settings",
    dependencies=[Depends(require_active_csrf)],
)
async def put_context_settings(
    journal_id: BankId,
    context_id: BankId,
    body: SwitchIn,
    request: Request,
    principal: Principal = Depends(require_platform_admin),
    db=Depends(get_db),
):
    read = await _bank(request).read(journal_path(journal_id))
    if context_id not in service.context_ids(read):
        raise not_found()
    cleared = await service.set_context(db, journal_id, context_id, body.enabled, principal.user.id)
    _audit(
        db,
        request,
        principal,
        "writing_bank.context_updated",
        context_id,
        journal_id=journal_id,
        enabled=body.enabled,
        default_cleared=cleared,
    )
    await db.flush()
    return ok((await service.load_choices(db)).context_settings(journal_id, context_id))


@router.put("/default", dependencies=[Depends(require_active_csrf)])
async def put_default(
    body: DefaultIn,
    request: Request,
    principal: Principal = Depends(require_platform_admin),
    db=Depends(get_db),
):
    await service.set_default(
        _bank(request), db, body.journal_id, body.context_id, principal.user.id
    )
    _audit(
        db,
        request,
        principal,
        "writing_bank.default_updated",
        body.context_id or "none",
        journal_id=body.journal_id,
        context_id=body.context_id,
    )
    await db.flush()
    return ok((await service.load_choices(db)).default_view())
