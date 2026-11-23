"""The code rows of the result package: the command that replays the confirmatory estimates by the
second computation, and the digest of that computation's code.

The pipeline's own code has no digest here: the lockfile digest of the environment pins it."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import logos_recompute.core as recompute_core
from logos_contract.handoff import Lock

from logos_execution import names

#: The option of the second computation for each object it reads, and the schema of that object.
_OBJECTS = (
    ("snapshot", names.SNAPSHOT),
    ("plan", names.PLAN),
    ("lock", names.LOCK),
    ("bundle", names.BUNDLE),
)
REPORT_FILE = "recompute_report.json"
PROGRAMS_ID = "locked-programs"
SECOND_ID = "second-computation"


def schema_file(schema_id: str) -> str:
    return schema_id.replace("/", ".") + ".json"


def replication_code(lock: Lock, primary_source: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    """The two code rows. The command names each file relative to the package; the data file is
    the researcher's own, which the package does not hold, so its name and digest are stated."""
    data_name = str((primary_source or {}).get("filename") or "<the primary data file>")
    data_sha = (primary_source or {}).get("sha256")
    flags = " ".join(f"--{flag} {schema_file(schema)}" for flag, schema in _OBJECTS)
    command = (
        f"python -I -m logos_recompute.core --csv {data_name} {flags} --out {REPORT_FILE}"
    )
    code_bytes = Path(recompute_core.__file__).read_bytes()
    return [
        {
            "code_id": PROGRAMS_ID,
            "entrypoint": (
                "replays each locked program with the second computation; exit code 0 means every "
                f"program matched. Needs the researcher's own copy of {data_name}"
                + (f" (sha256 {data_sha})" if data_sha else "")
                + "; the data is not in the package. sha256 is the digest of the locked programs"
            ),
            "command": command,
            "sha256": lock.program_hash,
        },
        {
            "code_id": SECOND_ID,
            "entrypoint": "logos_recompute.core: the code of the second computation, not of the "
            "pipeline; sha256 is the digest of its source file",
            "command": "python -I -m logos_recompute.core",
            "sha256": hashlib.sha256(code_bytes).hexdigest(),
        },
    ]
