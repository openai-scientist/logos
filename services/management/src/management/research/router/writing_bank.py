"""The Writing Bank as a researcher reads it before a paper is written (WB-101 to WB-104): the
journals and contexts an administrator offers, and the cards of the library they link to."""

from typing import Annotated, Any

from fastapi import APIRouter, Depends, Path, Request
from sqlalchemy.ext.asyncio import AsyncSession

from management.core.responses import ApiResponse, ok
from management.core.sessions import require_active_principal
from management.db.session import get_db
from management.research.models import WRITING_BANK_ID_LENGTH
from management.research.writing_bank import frame as frames
from management.research.writing_bank.client import library_path

router = APIRouter(
    prefix="/writing-bank", tags=["writing frame"], dependencies=[Depends(require_active_principal)]
)

ID_PATTERN = rf"^[A-Za-z0-9][A-Za-z0-9._-]{{0,{WRITING_BANK_ID_LENGTH - 1}}}$"
BankId = Annotated[str, Path(pattern=ID_PATTERN)]
CollectionName = Annotated[str, Path(pattern=r"^[a-z][a-z-]{0,39}$")]


@router.get("/journals", response_model=ApiResponse[dict[str, Any]])
async def list_offered(request: Request, db: AsyncSession = Depends(get_db)):
    """The journals and research contexts a paper may be written to."""
    return ok(await frames.offered_journals(request.app.state.writing_bank, db))


@router.get("/journals/{journal_id}/contexts/{context_id}", response_model=ApiResponse[dict])
async def get_offered_context(
    journal_id: BankId, context_id: BankId, request: Request, db: AsyncSession = Depends(get_db)
):
    """One offered research context in full, with its blueprint."""
    return ok(await frames.offered_context(request.app.state.writing_bank, db, journal_id,
                                           context_id))  # fmt: skip


@router.get("/library/{collection}", response_model=ApiResponse[dict[str, Any]])
async def get_library_bank(collection: CollectionName, request: Request):
    """Every entry of one collection."""
    read = await request.app.state.writing_bank.read(library_path(collection))
    return ok({"release": read.release, "stale": read.stale, "collection": collection,
               "items": read.body.get("items", [])})  # fmt: skip


@router.get("/library/{collection}/{entry_id}", response_model=ApiResponse[dict[str, Any]])
async def get_library_entry(collection: CollectionName, entry_id: BankId, request: Request):
    """One entry in full, with its links."""
    read = await request.app.state.writing_bank.read(library_path(collection, entry_id))
    return ok({"release": read.release, "stale": read.stale, "collection": collection,
               "entry": read.body.get("entry"), "links": read.body.get("links", [])})  # fmt: skip
