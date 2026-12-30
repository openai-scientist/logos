"""The runs of the agent's code: each call of its sandbox is a ``Run`` of the record, the failed
ones too, so the record counts every attempt."""

from __future__ import annotations

from typing import Any

from logos_data.objects import ExecutionStatus, OutputStatus, Run, digest
from logos_data.record import StudyRecord


def add_run(
    record: StudyRecord,
    *,
    command: str,
    image: str,
    version_id: str | None,
    execution_status: ExecutionStatus | None = None,
    output_status: OutputStatus | None = None,
    reason_code: str | None = None,
    status: str | None = None,
    tables: dict[str, str] | None = None,
    exit_code: int | None = None,
    output: dict[str, Any] | None = None,
    reads_outcome: bool = False,
    call_id: str | None = None,
    columns: list[str] | None = None,
) -> Run:
    """Record one run; ``output`` is what passed the disclosure check, never a row. A run has two
    statuses (how its code ran, what of its output may be shown); ``status``, the one status of
    before (``ok``, ``failed``...), is read as the two."""
    statuses: dict[str, Any] = (
        {"status": status}
        if status is not None
        else {
            "execution_status": execution_status,
            "output_status": output_status,
            "reason_code": reason_code,
        }
    )
    run = Run(
        command=command,
        tables=dict(tables or {}),
        image=image,
        **statuses,
        exit_code=exit_code,
        output=output,
        output_sha256=None if output is None else digest(output),
        reads_outcome=reads_outcome,
        sequence=record.count(Run),
        based_on=[version_id] if version_id else [],
        call_id=call_id,
        columns=columns,
    )
    return record.append(run)  # type: ignore[return-value]
