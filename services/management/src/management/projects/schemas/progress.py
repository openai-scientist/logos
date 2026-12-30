from typing import Literal

from pydantic import BaseModel, Field


class StageProgress(BaseModel):
    """The runs of one stage by how they stand."""

    kind: Literal["data", "question", "design", "execution"]
    completed: int
    working: int = Field(description="An agent is at it now")
    open: int = Field(description="Started, and nothing works in it now")
    ended: int = Field(description="Stopped, failed or abandoned")


class ProjectPerson(BaseModel):
    user_id: str
    display_name: str
    avatar_url: str | None


class ProjectProgress(BaseModel):
    project_id: str
    stages: list[StageProgress] = Field(description="The four stages in the order of the work")
    people: list[ProjectPerson] = Field(description="The first few active members, by name")
    people_count: int
