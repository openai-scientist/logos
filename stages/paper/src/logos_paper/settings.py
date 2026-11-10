"""Run settings of the paper engine. The Platform sends them with each run (admin API)."""

from pydantic import BaseModel, Field


class PaperSettings(BaseModel):
    min_main_figures: int = Field(3, ge=1)  # main figures a paper needs
    doi_timeout_seconds: float = Field(20.0, gt=0)  # one DOI lookup at doi.org
    low_power: float = Field(0.8, gt=0, lt=1)  # simulated power below which a design is weak
    vision_review: bool = True  # the Figure Reviewer looks at the rendered figures
