"""One answer shape for an arm of the bench.

Both arms (the Logos run and a coding agent on the same model) write one JSON file of this shape per
task. ``answer.schema.json`` next to this file is the schema of ``Answer``; a test keeps them equal.
A file that is missing or breaks the schema is an arm with no answer.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

Sign = Literal["positive", "negative", "none"]
#: ``tested``: the arm ran a test and reports it. ``nothing_tested``: the arm says it tested no
#: claim. ``no_answer``: the arm ended with no result.
AnswerStatus = Literal["tested", "nothing_tested", "no_answer"]


def sign_of(value: float) -> Sign:
    if value > 0:
        return "positive"
    return "negative" if value < 0 else "none"


class Answer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    #: The claim the arm tested: outcome and exposure column names, exactly as in the table.
    outcome: str = ""
    exposure: str = ""
    estimate: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None
    p: float | None = Field(default=None, ge=0, le=1)
    #: Direction of the estimate. Derived from ``estimate`` when it is absent.
    sign: Sign | None = None
    conclusion: str = ""
    #: The class the arm gives its result, in the words of the study's own categories.
    result_class: str | None = None
    #: The saved script, or the run id, that produced the numbers.
    source: str = ""
    status: AnswerStatus = "tested"

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if (self.ci_low is None) != (self.ci_high is None):
            raise ValueError("ci_low and ci_high come together")
        if self.ci_low is not None and self.ci_high is not None and self.ci_low > self.ci_high:
            raise ValueError("ci_low is above ci_high")
        if self.estimate is not None and self.sign is not None:
            if self.sign != sign_of(self.estimate):
                raise ValueError("sign disagrees with the estimate")
        elif self.sign is None and self.estimate is not None:
            self.sign = sign_of(self.estimate)
        return self


def answer_schema() -> dict:
    return Answer.model_json_schema()


def load_answer(path: Path) -> Answer | None:
    """The saved answer, or None when the file is missing, is not JSON or breaks the schema."""
    try:
        return Answer.model_validate(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError, ValidationError):
        return None
