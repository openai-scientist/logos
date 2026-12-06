"""The writing frame a researcher picks for a run, and the snapshot of the bank taken for it (logos
spec 11, WB-101 to WB-108, WB-201 to WB-205).

A researcher sees only what an admin offers: enabled journals, and their contexts that are
enabled. Confirming a context takes a snapshot of the bank's current release: the venue, the
context and its blueprint, the kinds of check, and every entry of each collection the writing
stage computes from. It is stored as the run's own input artifact, so the run, its revisions and
the screens that show it read one copy, and the stage never calls the bank (WB-202). A release
whose parity cases logos has not passed is refused (WB-106).
"""

import hashlib
import json
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from logos_contract import PLATFORM_EXPERIMENT_RESULT
from logos_contract.artifacts.writing_bank import (
    CHOSEN_DESIGN,
    FRAME_COLLECTIONS,
    FRAME_OPTIONAL,
    PLATFORM_WRITING_BANK_FRAME,
    WritingBankFrame,
    design_options,
    parity_for,
)
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.core.errors import APIError
from management.research.models import RunArtifact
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


def frame_required(settings, bank: WritingBankClient | None) -> bool:
    """Whether the writing stage waits for a frame: as the Platform's settings say, else whenever
    a bank is configured (WB-106). A Platform without a bank writes to the generic profile."""
    required = getattr(settings, "writing_bank_required", None)
    if required is not None:
        return bool(required)
    return bool(bank is not None and bank.configured)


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


async def run_frame(db: AsyncSession, run_id) -> RunArtifact | None:
    """The run's frame, the latest one stored."""
    rows = (
        await db.scalars(
            select(RunArtifact)
            .where(
                RunArtifact.run_id == run_id,
                RunArtifact.stage_run_id.is_(None),
                RunArtifact.schema_id == PLATFORM_WRITING_BANK_FRAME,
            )
            .order_by(RunArtifact.created_at.desc(), RunArtifact.version.desc())
        )
    ).all()
    return rows[0] if rows else None


def frame_view(artifact: RunArtifact | None) -> dict[str, Any] | None:
    """What the run keeps of its frame (WB-105): the journal, the context and the release."""
    if artifact is None:
        return None
    meta = artifact.artifact_metadata or {}
    return {
        "artifact_id": str(artifact.id),
        "journal_id": meta.get("journal_id"),
        "context_id": meta.get("context_id"),
        "bank_release": meta.get("bank_release"),
        "bank_commit": meta.get("bank_commit"),
        "content_hash": meta.get("content_hash"),
        "parity_cases": meta.get("parity_cases"),
        "designs": meta.get("designs") or {},
        "captured_at": meta.get("captured_at"),
        "version": artifact.version,
    }


async def store(db: AsyncSession, store, run, frame: WritingBankFrame) -> RunArtifact:
    """Keep the snapshot as the run's own input artifact, a new version each time it is taken."""
    data = json.dumps(frame.model_dump(mode="json", by_alias=True)).encode("utf-8")
    key = f"runs/{run.id}/inputs/{uuid4().hex}/{FRAME_FILE}"

    async def chunks(data: bytes = data):
        yield data

    stored = await store.put(key, chunks())
    previous = await run_frame(db, run.id)
    artifact = RunArtifact(
        run_id=run.id,
        stage_run_id=None,
        schema_id=PLATFORM_WRITING_BANK_FRAME,
        version=(previous.version or 0) + 1 if previous else 1,
        is_primary=False,
        artifact_metadata={
            "origin": ORIGIN,
            "journal_id": frame.journal_id,
            "context_id": frame.context_id,
            "bank_release": frame.release.release,
            "bank_commit": frame.release.bank_commit,
            "content_hash": frame.release.content_hash,
            "parity_cases": frame.parity.cases,
            "designs": {k: v.model_dump() for k, v in frame.designs.items()},
            "captured_at": frame.captured_at.isoformat(),
        },
        kind="other",
        filename=FRAME_FILE,
        content_type="application/json",
        storage_key=key,
        size_bytes=stored.size_bytes,
        sha256=stored.sha256 or hashlib.sha256(data).hexdigest(),
    )
    db.add(artifact)
    await db.flush()
    return artifact


async def record_methods(db: AsyncSession, store, run_id) -> list[str]:
    """The methods the run's experiment result names, from its newest copy; none without one."""
    artifact = (
        await db.scalars(
            select(RunArtifact)
            .where(
                RunArtifact.run_id == run_id,
                RunArtifact.schema_id == PLATFORM_EXPERIMENT_RESULT,
            )
            .order_by(RunArtifact.created_at.desc())
        )
    ).first()
    if artifact is None:
        return []
    body = b"".join([chunk async for chunk in store.open(artifact.storage_key)])
    try:
        spec = json.loads(body)["protocol"]["specification"]
        return list(dict.fromkeys(spec["classification"]["methods"]))
    except (ValueError, KeyError, TypeError):
        return []


async def open_methods(
    bank: WritingBankClient, db: AsyncSession, store, run_id
) -> list[dict[str, Any]]:
    """The record's methods the bank's design table leaves to the researcher (WB-453), each with
    the designs and evidence types the bank offers for it, named as the bank names them."""
    methods = [m for m in await record_methods(db, store, run_id) if m in CHOSEN_DESIGN]
    if not methods or not bank.configured:
        return []
    types = (await bank.read(library_path("evidence-types"))).body.get("items", [])
    designs = {d["id"]: d for d in (await bank.read(library_path("designs"))).body.get("items", [])}
    names = {t["id"]: t.get("name") for t in types}
    return [
        {
            "method": m,
            "options": [
                {
                    **o,
                    "design_name": (designs.get(o["design"]) or {}).get("name"),
                    "assignment": (designs.get(o["design"]) or {}).get("assignment"),
                    "evidence_name": names.get(o["evidence_type"]),
                }
                for o in design_options(types, m)
            ],
        }
        for m in methods
    ]
