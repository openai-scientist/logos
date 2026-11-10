"""The check of a run that carried a second file: the replication was tried on that file.

A run started with ``--validation-file`` has two files: the first is analysed, the second is a
validation source. The check reads the saved hand-off objects and answers three questions. Does the
snapshot name a validation source whose file differs from the primary's (and from the given file,
when it is at hand)? Did a candidate reach the tier ``replicated``, or did the plan's external
validation produce a result? If no candidate reached the tier, the reason says so in plain words.
A missing object is ``unproven``; the check never passes by default.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any

from logos_contract.handoff import (
    HANDOFF_SCHEMAS,
    AnalysisPlan,
    ConfirmationTier,
    DatasetSnapshot,
    EvidenceBundle,
)
from pydantic import ValidationError

from logos_eval.e2e_checks import FAIL, PASS, UNPROVEN, Check, load_saved, rollup

KEY = "replication"
TITLE = "Replication on the second file"
VALIDATION_KIND = "validation"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _load(objects: Mapping[str, Any], cls: type) -> tuple[Any, str | None]:
    schema_id = HANDOFF_SCHEMAS[cls]
    if schema_id not in objects:
        return None, f"{schema_id} was not saved"
    try:
        return cls.model_validate(objects[schema_id]), None
    except ValidationError as exc:
        return None, f"{schema_id} does not match the contract ({exc.error_count()} errors)"


def check_replication(objects: Mapping[str, Any], validation_sha256: str | None = None) -> Check:
    snapshot, e_snap = _load(objects, DatasetSnapshot)
    plan, e_plan = _load(objects, AnalysisPlan)
    bundle, e_bundle = _load(objects, EvidenceBundle)
    absent = [e for e in (e_snap, e_plan, e_bundle) if e]
    if absent:
        return Check(KEY, TITLE, UNPROVEN, "; ".join(absent))

    def fail(reason: str, **detail: Any) -> Check:
        return Check(KEY, TITLE, FAIL, reason, detail)

    primaries = [s.get("sha256") for s in snapshot.sources if s.get("role") == "primary"]
    validations = [s for s in snapshot.sources if s.get("role") == VALIDATION_KIND]
    if not validations:
        return fail("the snapshot names no validation source: the second file did not arrive")
    shas = {s.get("sha256") for s in validations}
    if None in shas or not primaries or None in primaries:
        return Check(KEY, TITLE, UNPROVEN, "a source of the snapshot has no sha256")
    if shas & set(primaries):
        return fail("the validation source is the same file as the primary one")
    if validation_sha256 is not None and validation_sha256 not in shas:
        return fail(
            "the validation source is not the file given with --validation-file",
            snapshot_sha256=sorted(shas),
            given_sha256=validation_sha256,
        )
    ids = {str(s.get("id")) for s in validations}
    named = {
        hid: entry
        for hid, entry in (plan.external_validation or {}).items()
        if entry.get("source_id") in ids
    }
    results = [
        e for e in bundle.robustness if e.get("kind") == VALIDATION_KIND and not e.get("reason")
    ]
    replicated = [
        c.claim_key for c in bundle.candidates if c.confirmation_tier == ConfirmationTier.replicated
    ]
    detail: dict[str, Any] = {
        "validation_sha256": sorted(shas),
        "primary_sha256": primaries,
        "planned": sorted(named),
        "results": len(results),
        "replicated_candidates": replicated,
        "candidates": [c.claim_key for c in bundle.candidates],
    }
    if replicated:
        return Check(
            KEY, TITLE, PASS, "replicated on the second file: " + ", ".join(replicated), detail
        )
    if not named:
        return Check(
            KEY, TITLE, FAIL, "the plan names no external validation on the second file", detail
        )
    if not results:
        return Check(
            KEY,
            TITLE,
            FAIL,
            f"the plan names an external validation for {len(named)} hypothesis(es), "
            "but execution recorded no result on the second file",
            detail,
        )
    return Check(
        KEY,
        TITLE,
        PASS,
        f"the second file gave {len(results)} validation result(s); no candidate reached the "
        "tier replicated, so no finding of the first file was carried to it",
        detail,
    )


def extend_proof(proof: dict[str, Any], out: Path, validation_csv: Path | None) -> Check:
    """Add the check to a built proof and recompute its overall result."""
    sha = file_sha256(validation_csv) if validation_csv is not None else None
    check = check_replication(load_saved(out).objects, sha)
    proof["checks"].append(asdict(check))
    proof["overall"] = rollup(c["status"] for c in proof["checks"])
    return check
