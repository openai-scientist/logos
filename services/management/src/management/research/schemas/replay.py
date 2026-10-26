from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field


class ReplayRecord(BaseModel):
    record_id: str = Field(description="`<engine run id>/<experiment id>`.")
    outcome: Literal["reproduced", "not_reproduced", "pending"]
    differences: list[str] = Field(
        description='One line per difference: "<field>: <old> -> <new>".'
    )


class ReplayItem(BaseModel):
    replay_job_id: UUID
    source_job_id: UUID
    stage_run_id: UUID
    state: Literal["queued", "running", "finished"]
    status: str | None = Field(
        default=None, description="The status of the replay's result; null while it is pending."
    )
    records: list[ReplayRecord]
