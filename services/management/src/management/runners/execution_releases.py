"""Validate the signed result of a Local Node execution job."""

from typing import Annotated, Any, Literal

from logos_contract.artifacts import DataCard
from logos_contract.jobs import DiagnosticResult, Estimate
from pydantic import BaseModel, ConfigDict, Field, ValidationError

FAMILIES = {"prelude": "execution_prelude", "program": "analysis_program"}
SCOPES = {"prelude": "whole", "program": "confirmation"}
Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Word = Annotated[str, Field(pattern=r"^[A-Za-z0-9_.:-]{1,64}$")]
Text = Annotated[str, Field(max_length=1000, pattern=r"^[^\x00-\x1f\x7f-\x9f]*$")]
Rows = Annotated[int, Field(ge=100, multiple_of=10)]
Reason = Literal[
    "missing_variable",
    "levels",
    "too_few_rows",
    "not_converged",
    "separation",
    "unsupported",
    "error",
    "design_unsupported",
    "design_invalid",
    "undeclared_column",
    "calibration_failed",
]


class Closed(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Rehearsal(Closed):
    hypothesis_id: Word
    release_id: Text | None = None
    answer_equal: bool
    golden_equal: bool
    answer_sha256: Digest | None = None
    golden_sha256: Digest | None = None
    min_cell: int | None = None
    min_cell_from: Text | None = None
    problem: Text | None = None


class Prelude(Closed):
    family: Literal["execution_prelude"]
    content_sha256: Digest
    lock_check: list[Text] = Field(max_length=20)
    rehearsal: list[Rehearsal] = Field(max_length=256)
    cards: dict[Word, DataCard] = Field(max_length=256)


class ProgramIdentity(Closed):
    experiment_id: Word
    hypothesis_id: Word
    kind: Word


class ProgramGap(ProgramIdentity):
    not_computed: Reason


class PermutationUnits(Closed):
    column: Text
    n_units: int = Field(ge=5)


class ProgramEstimate(ProgramIdentity):
    estimate: Estimate
    n_used: Rows
    diagnostics: list[DiagnosticResult] = Field(max_length=64)
    fallback: Word | None = None
    se_method: Word | None = None
    permutation_p: float | None = None
    permutation_floor: float | None = None
    permutation_units: PermutationUnits | None = None
    permutation_failed: int | None = Field(default=None, ge=0)
    outcome_sd: float | None = None
    separation_merged: list[Text] | None = Field(default=None, max_length=64)
    marginal_effect: dict[str, Any] | None = None
    unmeasured_confounding: dict[str, Any] | None = None


class Program(Closed):
    family: Literal["analysis_program"]
    result: ProgramGap | ProgramEstimate


def _allowed_count(count: int | None) -> bool:
    return count is None or 5 <= count < 10 or (count >= 10 and count % 10 == 0)


def _twin_card(card: DataCard) -> bool:
    return (
        card.title == card.source.filename == "twin"
        and card.n_rows >= 100
        and not any(
            (
                card.description,
                card.unit_of_observation,
                card.access,
                card.caveats,
                card.decisions,
                card.gaps,
                card.sensitive,
                card.design,
                card.disclosure,
                card.split,
            )
        )
        and all(
            count is None or count == 0 or count >= 5
            for variable in card.variables
            for count in (
                variable.summary.n_valid,
                variable.summary.n_missing,
                *(level.count for level in variable.values),
            )
        )
    )


def valid_execution(result: dict) -> bool:
    try:
        if result["family"] == "execution_prelude":
            prelude = Prelude.model_validate(result, extra="forbid", strict=True)
            return all(_twin_card(card) for card in prelude.cards.values())
        program = Program.model_validate(result, extra="forbid", strict=True).result
    except ValidationError:
        return False
    if isinstance(program, ProgramGap):
        return True
    estimate = program.estimate
    return (
        estimate.n_used >= 100
        and estimate.n_used % 10 == 0
        and _allowed_count(estimate.min_cell)
        and _allowed_count(program.permutation_units.n_units if program.permutation_units else None)
    )


def matches_execution_job(result: dict, digest: dict, ask: dict) -> bool:
    """Bind the signed stage, scope and answer identity to the claimed job's immutable ask."""
    op = ask.get("op")
    lock = ask.get("lock") or {}
    spec_hash = lock.get("spec_hash", "")
    if (
        result["family"] != FAMILIES.get(op)
        or digest.get("row_scope") != SCOPES.get(op)
        or not lock.get("id")
        or len(spec_hash) != 64
        or any(c not in "0123456789abcdef" for c in spec_hash)
    ):
        return False
    if op == "prelude":
        hypotheses = {h.get("id") for h in ask["plan"]["hypotheses"]}
        return result["cards"].keys() <= hypotheses and all(
            entry["hypothesis_id"] in hypotheses for entry in result["rehearsal"]
        )
    program = ask.get("program") or {}
    answer = result["result"]
    return (
        answer["experiment_id"] == program.get("experiment_id")
        and answer["hypothesis_id"] == next(iter(program.get("hypothesis_ids", [])), None)
        and answer["kind"] == ask.get("kind")
        and set(answer.get("separation_merged") or []) <= set(program.get("covariates", []))
    )


def released_execution(result: dict) -> dict:
    if result["family"] == "analysis_program":
        return result["result"]
    return {key: value for key, value in result.items() if key != "family"}
