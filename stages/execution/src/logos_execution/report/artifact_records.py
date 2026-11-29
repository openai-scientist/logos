"""The files the engine wrote beside the result package, as the package lists them: each with the
digest of its stored bytes, read back from the store."""

from __future__ import annotations

import hashlib
from typing import Any

from logos_engine import RunContext

from logos_execution import names

_KIND = {names.RECORDS_FILE: "log", names.TRACE_FILE: "trace"}
#: The bundle and the records hold aggregates of confirmatory rows, no rows.
_RESTRICTED = frozenset({names.BUNDLE_FILE, names.RECORDS_FILE})
#: The outputs the stage publishes beside the package; the step also writes working files.
_PUBLISHED = frozenset(
    {
        names.BUNDLE_FILE,
        names.RECORDS_FILE,
        names.RESULTS_FILE,
        names.FINDING_FILE,
        names.STORY_FILE,
        names.TRACE_FILE,
    }
)
_MEDIA = {".json": "application/json", ".md": "text/markdown"}


def artifact_records(ctx: RunContext, own_file: str) -> list[dict[str, Any]]:
    """One record per published output this step wrote before the package. A file
    that cannot be read back is left out, so the package never lists a digest it did not check;
    ``checksum_verified`` is true when the stored bytes hash to the digest the engine recorded."""
    found: list[dict[str, Any]] = []
    # a context that keeps no written outputs lists none, and the package names the gap
    for name, recorded in sorted((getattr(ctx, "written", None) or {}).items()):
        if name not in _PUBLISHED or name == own_file:
            continue
        try:
            stored = ctx.read_written(name)
        except (OSError, KeyError):
            continue
        digest = hashlib.sha256(stored).hexdigest()
        found.append(
            {
                "artifact_id": f"ART-{name}",
                "kind": _KIND.get(name, "other"),
                "uri": name,
                "sha256": digest,
                "size_bytes": len(stored),
                "media_type": _MEDIA.get(name[name.rfind(".") :], "application/octet-stream"),
                "run_id": None,
                "deviation_id": None,
                "access": "restricted" if name in _RESTRICTED else "open",
                "included": True,
                "withheld_reason": None,
                "checksum_verified": digest == recorded,
            }
        )
    return found
