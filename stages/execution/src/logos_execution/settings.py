"""Run settings of the execution engine. The Platform sends them with each run (admin API)."""

from pydantic import BaseModel, Field


class ExecutionSettings(BaseModel):
    negative_control_k: int = Field(20, ge=0)  # permuted-exposure runs per primary row
    # A row is not tested when more than this share of its permuted runs is significant.
    negative_control_max_share: float = Field(0.2, ge=0, le=1)
    min_residual_df: int = Field(10, ge=1)  # a fit with fewer residual df is withheld
    job_attempts: int = Field(3, ge=1)  # tries of the runner job after a technical failure
    job_timeout_seconds: int = Field(1800, gt=0)  # longest wait for one job
    # The runner stops a job after job_timeout_seconds; the engine waits this much longer.
    job_wait_margin_seconds: int = Field(600, ge=0)
    code_max_turns: int = Field(12, ge=1)  # model turns of the coding agent for one row
    code_max_tokens: int = Field(150_000, ge=1)  # model tokens of the coding agent for one row
