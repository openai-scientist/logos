import re
from enum import StrEnum

from pydantic import BaseModel, ConfigDict

CONTRACT_VERSION = "1.0.0"


class ContractModel(BaseModel):
    model_config = ConfigDict(extra="ignore", populate_by_name=True)


class Phase(StrEnum):
    drafting = "drafting"
    reviewing = "reviewing"
    revising = "revising"
    awaiting_researcher = "awaiting_researcher"
    published = "published"
    failed = "failed"
    cancelled = "cancelled"
    paused = "paused"


TERMINAL_PHASES = frozenset({Phase.published, Phase.failed, Phase.cancelled})


class PauseReason(StrEnum):
    researcher = "researcher"
    interrupted = "interrupted"
    budget = "budget"
    runner_offline = "runner_offline"


class InteractionMode(StrEnum):
    light = "light"
    auto = "auto"


class Severity(StrEnum):
    blocking = "blocking"
    major = "major"
    minor = "minor"


class FindingKind(StrEnum):
    fix = "fix"
    needs_evidence = "needs_evidence"


class GateKind(StrEnum):
    question = "question"
    artifact_review = "artifact_review"


class EventClass(StrEnum):
    lifecycle = "lifecycle"
    activity = "activity"


class ModelRole(StrEnum):
    stage = "stage"
    review = "review"
    vision = "vision"


def is_compatible(version: str) -> bool:
    match = re.fullmatch(r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)(?:\.(0|[1-9][0-9]*))?", version)
    return bool(match and match[1] == CONTRACT_VERSION.split(".")[0])


def parse_schema_id(schema_id: str) -> tuple[str, int]:
    match = re.fullmatch(r"([a-z][a-z0-9_]*(?:\.[a-z][a-z0-9_]*)*)/v([1-9][0-9]*)", schema_id)
    if not match:
        raise ValueError("invalid schema id; expected name/v<positive major>")
    return match[1], int(match[2])


PLATFORM_DATASET = "platform.dataset/v1"
# The results of an experiment run outside Logos, handed in as one package.
PLATFORM_EXPERIMENT_RESULT = "platform.experiment_result/v1"
EXPERIMENT_DESIGN_EXPERIMENT_INDEX = "experiment_design.experiment_index/v2"
REVIEW_FINDINGS = "review.findings/v1"
REVISION_RESPONSE = "revision.response/v1"
REVISION_DIFF = "revision.diff/v1"
HYPOTHESIS_HYPOTHESES = "hypothesis.hypotheses/v2"
EXPERIMENT_DESIGN_EXP_PLAN = "experiment_design.exp_plan/v1"
# The researcher's records of the design stage, published as they are written so a stage run that
# stops before it ends keeps them.
EXPERIMENT_DESIGN_DECISIONS = "experiment_design.decisions/v1"
EXECUTION_RESULTS = "execution.results/v1"
# The research tree file of an explore round, which the Platform hands to the round that confirms.
EXECUTION_RESEARCH_TREE = "execution.research_tree/v1"
EVIDENCE_RECORDS = "evidence.records/v1"
# The story of a stage: its facts, decisions, limitations and figures, built by code.
STAGE_STORY = "stage.story/v1"
PROJECT_VIEWS = "platform.project_views/v1"
SELECTION_HYPOTHESIS_IDS = "hypothesis_ids"
FAILURE_ENGINE_RUN_LOST = "engine_run_lost"
FAILURE_STAGE_TIME_LIMIT = "STAGE_TIME_LIMIT"
