"""What a run that ended without a result package still tells the researcher.

First what the finished stages produced (the question, the hypotheses, what the plan would
compare), then where and why it stopped, then what to do. Code copies the words of the stored
hypotheses and plan and adds nothing of its own to them. No result artifact is read, and neither
is an engine's account of a gap, so no computed number can be shown here.
"""

import json
from typing import Any

from logos_contract import (
    FAILURE_ENGINE_RUN_LOST,
    HYPOTHESIS_HYPOTHESES,
    PLATFORM_EXPERIMENT_RESULT,
)
from logos_contract.handoff import HANDOFF_SCHEMAS, AnalysisPlan, HypothesisSet
from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from management.datasets.governance import versions_allowed
from management.research.admission import run_language
from management.research.healing import failure_code
from management.research.models import ResearchRun, RunArtifact, RunEvent, StageRun
from management.research.orchestrator import current_stage
from management.research.schemas.runs import Recovery, RunItem, RunOutcome

PLAN_SCHEMA = HANDOFF_SCHEMAS[AnalysisPlan]
HYPOTHESIS_SCHEMAS = (HANDOFF_SCHEMAS[HypothesisSet], HYPOTHESIS_HYPOTHESES)
_NO_RESULT_STATUSES = ("failed", "stopped", "budget_exceeded", "completed")

_STAGES = {
    "en": {
        "dataset": "data",
        "hypothesis": "hypothesis",
        "experiment_design": "experiment design",
        "execution": "execution",
    },
    "vi": {
        "dataset": "dữ liệu",
        "hypothesis": "giả thuyết",
        "experiment_design": "thiết kế thí nghiệm",
        "execution": "thực thi",
    },
}
#: Why a stage failed, by failure code; a code not listed is shown as it is.
_WHY = {
    "en": {
        FAILURE_ENGINE_RUN_LOST: "the engine lost the run",
        "ENGINE_EVENTS_LOST": "the engine's final events never arrived",
        "ENGINE_UNREACHABLE": "the engine could not be reached",
        "PROVIDER_UNAVAILABLE": "the model provider was not answering",
        "PLATFORM_ERROR": "the engine could not reach the Platform",
        "ENGINE_ERROR": "the engine hit an internal error",
        "STAGE_INPUT_MISSING": "an earlier stage did not make something it needs",
        "INPUT_ARTIFACT_MISSING": "a stored input file is gone",
        "STAGE_TIME_LIMIT": "it reached the stage time limit",
        "ABANDONED": "a project manager abandoned the run",
    },
    "vi": {
        FAILURE_ENGINE_RUN_LOST: "engine làm mất lượt chạy",
        "ENGINE_EVENTS_LOST": "không nhận được các sự kiện cuối của engine",
        "ENGINE_UNREACHABLE": "không kết nối được với engine",
        "PROVIDER_UNAVAILABLE": "nhà cung cấp mô hình không trả lời",
        "PLATFORM_ERROR": "engine không kết nối được với nền tảng",
        "ENGINE_ERROR": "engine gặp lỗi nội bộ",
        "STAGE_INPUT_MISSING": "bước trước chưa tạo ra thứ bước này cần",
        "INPUT_ARTIFACT_MISSING": "một tệp đầu vào đã lưu không còn",
        "STAGE_TIME_LIMIT": "vượt giới hạn thời gian của bước",
        "ABANDONED": "quản lý dự án đã bỏ lượt chạy",
    },
}
_WORDS = {
    "en": {
        "question": "Your question: {text}",
        "hypothesis": "Hypothesis {id}: {text}",
        "plan": "Planned comparison {id}: {exposure} and {outcome}; {adjusted}",
        "adjusted": "adjusting for {columns}",
        "unadjusted": "no adjustment",
        "failed": "The run failed at the {stage} stage: {why}.",
        "stopped": "The run was stopped at the {stage} stage.",
        "budget_exceeded": "The run used its token budget at the {stage} stage.",
        "completed": "The run ended after the {stage} stage without a result package.",
        "error": "error {code}",
        "send_back": "Send the {stage} stage back so it can try for what is missing.",
        "restart": "Start a new run.",
        "rerun": "Run the {stage} stage again once the cause is dealt with.",
        "raise_budget": "Raise the budget to go on.",
    },
    "vi": {
        "question": "Câu hỏi của bạn: {text}",
        "hypothesis": "Giả thuyết {id}: {text}",
        "plan": "So sánh dự kiến {id}: {exposure} và {outcome}; {adjusted}",
        "adjusted": "hiệu chỉnh theo {columns}",
        "unadjusted": "không hiệu chỉnh",
        "failed": "Lượt chạy bị lỗi ở bước {stage}: {why}.",
        "stopped": "Lượt chạy đã bị dừng ở bước {stage}.",
        "budget_exceeded": "Lượt chạy đã dùng hết ngân sách token ở bước {stage}.",
        "completed": "Lượt chạy kết thúc sau bước {stage} mà không có gói kết quả.",
        "error": "mã lỗi {code}",
        "send_back": "Trả bước {stage} về để làm lại phần còn thiếu.",
        "restart": "Hãy bắt đầu một lượt chạy mới.",
        "rerun": "Chạy lại bước {stage} sau khi đã xử lý nguyên nhân.",
        "raise_budget": "Tăng ngân sách để chạy tiếp.",
    },
}


async def run_outcome(
    db: AsyncSession, app_state, run: ResearchRun, item: RunItem, recovery: Recovery
) -> RunOutcome | None:
    """None unless the run failed, stopped, used up its budget, or completed on a stage gap, and
    holds no result package."""
    if run.status not in _NO_RESULT_STATUSES or await _has_result(db, run):
        return None
    stage = await current_stage(db, run)
    gap = await _gap(db, run, stage) if run.status == "completed" else None
    if run.status == "completed" and gap is None:
        return None
    language = "vi" if await run_language(db, run) == "vi" else "en"
    words = _WORDS[language]
    key = stage.stage_key if stage else run.current_stage_key
    name = _STAGES[language].get(key, key) or "?"
    why = ""
    if run.status == "failed":
        code = failure_code(stage) if stage else "UNKNOWN"
        why = _WHY[language].get(code) or words["error"].format(code=code)
    return RunOutcome(
        learned=await _learned(db, app_state, run, item, words),
        stopped=words[run.status].format(stage=name, why=why),
        next_step=_next_step(language, stage, recovery, gap),
    )


async def _has_result(db, run) -> bool:
    found = await db.scalar(
        select(RunArtifact.id)
        .outerjoin(StageRun, StageRun.id == RunArtifact.stage_run_id)
        .where(
            RunArtifact.run_id == run.id,
            RunArtifact.schema_id == PLATFORM_EXPERIMENT_RESULT,
            or_(RunArtifact.stage_run_id.is_(None), StageRun.status != "SUPERSEDED"),
        )
        .limit(1)
    )
    return found is not None


async def _gap(db, run, stage) -> dict[str, Any] | None:
    """The record that the latest stage ended without what comes after it."""
    if stage is None:
        return None
    payloads = await db.scalars(
        select(RunEvent.payload)
        .where(
            RunEvent.run_id == run.id,
            RunEvent.stage_run_id == stage.id,
            RunEvent.type == "attention.required",
        )
        .order_by(RunEvent.seq.desc())
    )
    return next((p for p in payloads if p.get("reason") == "next_stage_input_missing"), None)


def _next_step(language: str, stage, recovery: Recovery, gap) -> str:
    words, names = _WORDS[language], _STAGES[language]
    send_back = (
        (gap.get("target_stage_key") or (stage.stage_key if stage else None))
        if gap
        else ((stage.failure or {}).get("send_back_to") if stage else None)
    )
    if send_back:
        return words["send_back"].format(stage=names.get(send_back, send_back))
    if recovery.action in {"rerun", "raise_budget"}:
        # what to do, not the recovery reason again: item.recovery already says why
        name = names.get(stage.stage_key, stage.stage_key) if stage else "?"
        return words[recovery.action].format(stage=name)
    return words["restart"]


async def _learned(db, app_state, run, item: RunItem, words) -> list[str]:
    lines = []
    if item.case.problem:
        lines.append(words["question"].format(text=item.case.problem.text))
    # what a stage wrote from the data is not shown once the data may no longer be used
    versions = (run.dataset_version_id, run.validation_dataset_version_id)
    if not await versions_allowed(db, run.project_id, versions):
        return lines
    rows = await db.scalars(
        select(RunArtifact)
        .join(StageRun, StageRun.id == RunArtifact.stage_run_id)
        .where(
            RunArtifact.run_id == run.id,
            RunArtifact.schema_id.in_((*HYPOTHESIS_SCHEMAS, PLAN_SCHEMA)),
            StageRun.status.in_(("COMPLETED", "ACCEPTED")),
        )
        .order_by(StageRun.iteration, StageRun.created_at, RunArtifact.version)
    )
    latest = {row.schema_id: row for row in rows}
    for schema in HYPOTHESIS_SCHEMAS:
        found = []
        for hypothesis in await _hypotheses(app_state, latest.get(schema)):
            statement = hypothesis.get("statement")
            if isinstance(statement, str) and statement.strip():
                found.append(
                    words["hypothesis"].format(
                        id=hypothesis.get("id") or "", text=statement.strip()
                    )
                )
        if found:
            lines += found
            break
    for hypothesis in await _hypotheses(app_state, latest.get(PLAN_SCHEMA)):
        program = hypothesis.get("program")
        if not isinstance(program, dict):
            continue
        exposure, outcome, covariates = (
            ", ".join(map(str, program.get(part) or []))
            for part in ("exposure", "outcome", "covariates")
        )
        if exposure and outcome:
            adjusted = (
                words["adjusted"].format(columns=covariates) if covariates else words["unadjusted"]
            )
            lines.append(
                words["plan"].format(
                    id=hypothesis.get("id") or "",
                    exposure=exposure,
                    outcome=outcome,
                    adjusted=adjusted,
                )
            )
    return lines


async def _hypotheses(app_state, artifact: RunArtifact | None) -> list[dict[str, Any]]:
    """The ``hypotheses`` of a stored hypothesis set or plan; empty when it cannot be read."""
    if artifact is None or not await app_state.file_store.exists(artifact.storage_key):
        return []
    body = b"".join([chunk async for chunk in app_state.file_store.open(artifact.storage_key)])
    try:
        found = json.loads(body).get("hypotheses")
    except (ValueError, AttributeError):
        return []
    return [h for h in found if isinstance(h, dict)] if isinstance(found, list) else []
