"""The writing frame a researcher picks for a run, and the snapshot of the bank taken for it (logos
spec 11, WB-101 to WB-108, WB-201 to WB-205).

A researcher sees only what an admin offers: enabled journals, and their contexts that are
enabled. Confirming a context takes a snapshot of the bank's current release: the venue, the
context and its blueprint, the kinds of check, and every entry of each collection the writing
stage computes from. It is stored as the run's own input artifact, so the run, its revisions and
the screens that show it read one copy, and the stage never calls the bank (WB-202). A release
whose parity cases logos has not passed is refused (WB-106).
"""

from datetime import UTC, datetime
from typing import Any

from logos_contract.artifacts.writing_bank import (
    CHOSEN_DESIGN,
    FRAME_COLLECTIONS,
    FRAME_OPTIONAL,
    WritingBankFrame,
    design_options,
    parity_for,
)
from pydantic import ValidationError
from sqlalchemy.ext.asyncio import AsyncSession

from management.core.errors import APIError
from management.research.writing_bank.client import (
    CHECKS_PATH,
    JOURNALS_PATH,
    WritingBankClient,
    context_path,
    journal_path,
    library_path,
    not_found,
)
from management.research.writing_bank.service import context_ids, load_choices

#: How a frame artifact says where it came from.
ORIGIN = "writing_bank"
FRAME_FILE = "writing_bank_frame.json"


def not_offered() -> APIError:
    return APIError(
        409,
        "WRITING_BANK_NOT_ENABLED",
        "This journal or research context is not offered. Pick one from the list.",
    )


async def offered_journals(bank: WritingBankClient, db: AsyncSession) -> dict[str, Any]:
    """The journals and contexts a researcher may pick (WB-101): only what an admin enabled."""
    choices = await load_choices(db)
    listing = await bank.read(JOURNALS_PATH)
    items = []
    for item in listing.body.get("items", []):
        if not choices.journal_enabled(item["id"]):
            continue
        read = await bank.read(journal_path(item["id"]))
        contexts = [
            c for c in read.body.get("contexts", []) if choices.context_enabled(item["id"], c["id"])
        ]
        if contexts:
            items.append({**item, "contexts": contexts})
    return {
        "release": listing.release,
        "stale": listing.stale,
        "includes_drafts": listing.release.get("includes_drafts"),
        "items": items,
        "default": choices.default_view(),
    }


async def offered_context(
    bank: WritingBankClient, db: AsyncSession, journal_id: str, context_id: str
) -> dict[str, Any]:
    """One offered context in full, to read before confirming it (WB-102 to WB-104)."""
    choices = await load_choices(db)
    if not (
        choices.journal_enabled(journal_id) and choices.context_enabled(journal_id, context_id)
    ):
        raise not_offered()
    read = await bank.read(context_path(journal_id, context_id))
    return {
        "release": read.release,
        "stale": read.stale,
        "journal": read.body.get("journal"),
        "context": read.body.get("context"),
        "blueprint": read.body.get("blueprint"),
        "techniques": read.body.get("techniques") or [],
    }


async def capture(
    bank: WritingBankClient,
    db: AsyncSession,
    journal_id: str,
    context_id: str,
    designs: dict[str, dict[str, Any]] | None = None,
) -> WritingBankFrame:
    """The snapshot of one offered context, every body read from one release (WB-201)."""
    choices = await load_choices(db)
    if not (
        choices.journal_enabled(journal_id) and choices.context_enabled(journal_id, context_id)
    ):
        raise not_offered()
    release, stale = await bank.release(force=True)
    if stale:
        raise bank.error
    parity = parity_for(release["release"], release.get("bank_commit") or "")
    if parity is None:
        raise APIError(
            409,
            "WRITING_BANK_RELEASE_UNCHECKED",
            f"The writing bank's release {release['release']} (code "
            f"{(release.get('bank_commit') or 'unknown')[:12]}) has no parity cases that the "
            "writing stage passed, so it cannot frame a paper yet. Ask an admin to check the "
            "release with logos first.",
        )
    venue = await bank.read(journal_path(journal_id))
    if context_id not in context_ids(venue):
        raise not_found()
    context = await bank.read(context_path(journal_id, context_id))
    checks = await bank.read(CHECKS_PATH)
    collections = {}
    reads = [venue, context, checks]
    for name in FRAME_COLLECTIONS:
        read = await bank.read(library_path(name))
        reads.append(read)
        collections[name] = read.body.get("items", [])
    for name in FRAME_OPTIONAL:
        # Taken when the bank serves it; a bank without it frames the paper all the same.
        try:
            read = await bank.read(library_path(name))
        except APIError:
            continue
        reads.append(read)
        collections[name] = read.body.get("items", [])
    if {r.release["release"] for r in reads} != {release["release"]}:
        raise APIError(
            409,
            "WRITING_BANK_RELEASE_CHANGED",
            "The writing bank moved to another release while the frame was read. Confirm the "
            "frame again.",
        )
    journal = venue.body.get("journal") or {}
    journal = {k: v for k, v in journal.items() if k != "summary"}
    try:
        return WritingBankFrame.model_validate(
            {
                "release": {
                    "release": release["release"],
                    "date": release.get("date") or "",
                    "contentHash": release["content_hash"],
                    "bankCommit": release["bank_commit"],
                },
                "journal_id": journal_id,
                "context_id": context_id,
                "journal": journal,
                "context": context.body.get("context") or {},
                "blueprint": context.body.get("blueprint") or {},
                "checks": checks.body.get("items", []),
                "collections": collections,
                # The bank's routes serve no aliases; logos reads current ids only, and its parity
                # cases pass without them.
                "aliases": {},
                "parity": parity.model_dump(by_alias=True),
                "designs": designs or {},
                "captured_at": datetime.now(UTC),
            }
        )
    except ValidationError as exc:
        first = "; ".join(e["msg"] for e in exc.errors()[:2])
        raise APIError(
            502, "WRITING_BANK_UNAVAILABLE", f"The writing bank's frame is not usable: {first}"
        ) from None


def frame_view(frame: WritingBankFrame, run_id: str) -> dict[str, Any]:
    """What a paper keeps of its frame (WB-105): the journal, the context and the release."""
    return {
        "artifact_id": run_id, "version": 1,
        "journal_id": frame.journal_id, "context_id": frame.context_id,
        "bank_release": frame.release.release, "bank_commit": frame.release.bank_commit,
        "content_hash": frame.release.content_hash, "parity_cases": frame.parity.cases,
        "designs": {k: v.model_dump() for k, v in frame.designs.items()},
        "captured_at": frame.captured_at.isoformat(),
    }  # fmt: skip


async def open_methods(bank: WritingBankClient, methods: list[str]) -> list[dict[str, Any]]:
    """The methods of a study's record the bank's design table leaves to the researcher (WB-453),
    each with the designs and evidence types the bank offers for it, named as the bank names
    them."""
    methods = [m for m in methods if m in CHOSEN_DESIGN]
    if not methods or not bank.configured:
        return []
    types = (await bank.read(library_path("evidence-types"))).body.get("items", [])
    designs = {d["id"]: d for d in (await bank.read(library_path("designs"))).body.get("items", [])}
    names = {t["id"]: t.get("name") for t in types}
    return [
        {"method": m, "options": [
            {**o, "design_name": (designs.get(o["design"]) or {}).get("name"),
             "assignment": (designs.get(o["design"]) or {}).get("assignment"),
             "evidence_name": names.get(o["evidence_type"])}
            for o in design_options(types, m)]}
        for m in methods
    ]  # fmt: skip
