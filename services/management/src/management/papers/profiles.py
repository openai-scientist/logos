"""Schema and generation of editable paper research profiles."""

from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

from management.papers import client
from management.papers.models import PaperProfile

PROMPT_VERSION = "paper-profile-v1"


class Finding(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = ""
    page: int | None = Field(default=None, ge=1)
    chunk_id: str


class Style(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tone: str = ""
    math_density: str = ""
    evidence: str = ""


class Profile(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: str = ""
    authors: list[str] = Field(default_factory=list)
    year: int | None = Field(default=None, ge=1, le=9999)
    field: str = ""
    topics: list[str] = Field(default_factory=list)
    paper_type: str = ""
    research_questions: list[str] = Field(default_factory=list)
    methods: list[str] = Field(default_factory=list)
    datasets: list[str] = Field(default_factory=list)
    key_findings: list[Finding] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    style: Style = Field(default_factory=Style)
    summary: str = ""
    keywords: list[str] = Field(default_factory=list)

    @field_validator("summary")
    @classmethod
    def bounded_summary(cls, value: str) -> str:
        if len(value.split()) > 120:
            raise ValueError("Summary must not exceed 120 words")
        return value


class ProfilePatch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title: str | None = None
    authors: list[str] | None = None
    year: int | None = Field(default=None, ge=1, le=9999)
    field: str | None = None
    topics: list[str] | None = None
    paper_type: str | None = None
    research_questions: list[str] | None = None
    methods: list[str] | None = None
    datasets: list[str] | None = None
    key_findings: list[Finding] | None = None
    limitations: list[str] | None = None
    style: Style | None = None
    summary: str | None = None
    keywords: list[str] | None = None


def apply_patch(profile: dict, patch: ProfilePatch) -> Profile:
    changes = patch.model_dump(exclude_unset=True)
    for key in ("title", "field", "paper_type", "summary"):
        if key in changes and changes[key] is None:
            changes[key] = ""
    for key in (
        "authors",
        "topics",
        "research_questions",
        "methods",
        "datasets",
        "key_findings",
        "limitations",
        "keywords",
    ):
        if key in changes and changes[key] is None:
            changes[key] = []
    if "style" in changes and changes["style"] is None:
        changes["style"] = {}
    return Profile.model_validate(profile | changes)


async def embed(state: Any, project_id: UUID, file_id: UUID, sha: str, summary: str) -> None:
    if summary:
        async with client.client_for(state) as http:
            response = await http.post(
                f"/profile-embedding/{file_id}",
                json={"project_id": str(project_id), "sha256": sha, "summary": summary},
            )
            response.raise_for_status()


def item(row: PaperProfile) -> dict:
    return {
        "project_file_id": str(row.project_file_id),
        "sha256": row.sha256,
        "profile": row.profile,
        "model": row.model,
        "prompt_version": row.prompt_version,
        "edited_by": str(row.edited_by) if row.edited_by else None,
        "updated_at": row.updated_at,
    }
