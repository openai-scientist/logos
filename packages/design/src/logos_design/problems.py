"""What can be wrong with a design, by the codes of the ED specification.

A ``Problem`` names one rule or exception (``BR-ED-xx`` / ``EX-ED-xx``), the field it is about and
a sentence for the researcher. A blocking problem stops the submission; the others are warnings
the researcher resolves or keeps as a limitation. ``DesignError`` is raised where a call cannot go
on at all (an input that may not be pinned, a schema the core cannot read)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class Problem(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    code: str
    field: str
    message: str
    blocking: bool = True


class DesignError(Exception):
    """A call the design core refuses; ``code`` is the rule or exception it breaks."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def blocking(problems: list[Problem]) -> list[Problem]:
    return [p for p in problems if p.blocking]
