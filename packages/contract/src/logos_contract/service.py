from typing import Any, Literal, Self

from pydantic import Field, model_validator

from .base import ContractModel, parse_schema_id
from .review import ResearchProfile


class StepInfo(ContractModel):
    step_key: str
    label: str
    order: int = Field(ge=1)


class OutputDecl(ContractModel):
    schema_id: str = Field(alias="schema")
    primary: bool = False


class Capabilities(ContractModel):
    engine_key: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    engine_version: str
    contract_version: str
    stage_keys: list[str] = Field(min_length=1)
    input_schemas: list[str] = Field(default_factory=list)
    # The inputs without which a run of the engine cannot start; a subset of input_schemas.
    required_input_schemas: list[str] = Field(default_factory=list)
    # The inputs the engine reads from the stage before it, when it has one; a subset of
    # input_schemas. A run that starts at this engine needs none of them.
    reads_from_previous: list[str] = Field(default_factory=list)
    output_schemas: list[OutputDecl]
    steps: list[StepInfo]
    activity_types: list[str] = Field(default_factory=list)
    integrations: list[str] = Field(default_factory=list)
    optional_integrations: list[str] = Field(default_factory=list)
    providers: list[Literal["openai_compatible"]] = Field(
        default_factory=lambda: ["openai_compatible"]
    )
    auto_revision: bool
    feedback_schemas: list[str] = Field(default_factory=list)
    reuses_prior_run: bool = False
    # True when the engine has a revise entry step: a revision send-back reruns only from there.
    revises: bool = False
    profiles: list[ResearchProfile]
    # JSON Schema of the engine's admin settings; its property defaults are the defaults.
    settings_schema: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_capabilities(self) -> Self:
        if not any(profile.is_base for profile in self.profiles):
            raise ValueError("profiles must include base")
        if sum(output.primary for output in self.output_schemas) != 1:
            raise ValueError("output_schemas must contain exactly one primary")
        for schema in [
            *self.input_schemas,
            *self.feedback_schemas,
            *(output.schema_id for output in self.output_schemas),
        ]:
            parse_schema_id(schema)
        if any(not activity.startswith(self.engine_key + ".") for activity in self.activity_types):
            raise ValueError("activity_types must use engine_key prefix")
        if set(self.integrations) & set(self.optional_integrations):
            raise ValueError("integrations and optional_integrations must not overlap")
        return self

    def exact_support(self, profile: ResearchProfile) -> bool:
        return profile in self.profiles


class Health(ContractModel):
    status: Literal["ok", "degraded", "down"]
    engine_version: str
    contract_version: str
    active_runs: int = Field(ge=0)
    checks: dict[str, bool] | None = None
    last_error: str | None = None


class ArtifactMeta(ContractModel):
    schema_id: str = Field(alias="schema")
    version: int = Field(ge=1)
    primary: bool = False
    filename: str
    media_type: str
    sha256: str = Field(pattern=r"^[a-fA-F0-9]{64}$")
    review_round: int | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
