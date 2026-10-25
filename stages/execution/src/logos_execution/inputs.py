"""Read the typed inputs of a run."""

from __future__ import annotations

from logos_contract import HYPOTHESIS_HYPOTHESES
from logos_contract.artifacts import (
    DATASET_DATA_CARD,
    EXPERIMENT_DESIGN_EXPERIMENT_INDEX,
    DataCard,
    HypothesesArtifact,
)
from logos_contract.artifacts.experiment_design import ExperimentIndex
from logos_engine import RunContext, StepError
from pydantic import ValidationError

INPUT_MISSING = "INPUT_MISSING"
INPUT_INVALID = "INPUT_INVALID"


def read_input(ctx: RunContext, schema_id: str) -> bytes:
    found = ctx.input(schema_id)
    if found is None:
        raise StepError(INPUT_MISSING, f"The run has no input of schema {schema_id}.")
    return found.path.read_bytes()


def _parse(model, schema_id: str, data: bytes):
    try:
        return model.model_validate_json(data)
    except ValidationError as exc:
        raise StepError(INPUT_INVALID, f"The input {schema_id} is not valid: {exc}") from exc


def read_index_bytes(ctx: RunContext) -> bytes:
    return read_input(ctx, EXPERIMENT_DESIGN_EXPERIMENT_INDEX)


def parse_index(data: bytes) -> ExperimentIndex:
    return _parse(ExperimentIndex, EXPERIMENT_DESIGN_EXPERIMENT_INDEX, data)


def read_card(ctx: RunContext) -> DataCard:
    return _parse(DataCard, DATASET_DATA_CARD, read_input(ctx, DATASET_DATA_CARD))


def read_hypotheses(ctx: RunContext) -> HypothesesArtifact:
    data = read_input(ctx, HYPOTHESIS_HYPOTHESES)
    return _parse(HypothesesArtifact, HYPOTHESIS_HYPOTHESES, data)
