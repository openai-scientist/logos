"""The runs of the agent's code: each call of its sandbox is a ``Run`` of the record, the failed
ones too, so the record counts every attempt."""

from __future__ import annotations

from typing import Any

from logos_data.objects import Run, RunStatus, digest
from logos_data.record import StudyRecord


def add_run(
    record: StudyRecord,
    *,
    command: str,
    image: str,
    status: RunStatus,
    version_id: str | None,
    tables: dict[str, str] | None = None,
    exit_code: int | None = None,
    output: dict[str, Any] | None = None,
    reads_outcome: bool = False,
) -> Run:
    """Record one run; ``output`` is what passed the disclosure check, never a row."""
    run = Run(
        command=command,
        tables=dict(tables or {}),
        image=image,
        status=status,
        exit_code=exit_code,
        output=output,
        output_sha256=None if output is None else digest(output),
        reads_outcome=reads_outcome,
        sequence=record.count(Run),
        based_on=[version_id] if version_id else [],
    )
    return record.append(run)  # type: ignore[return-value]
