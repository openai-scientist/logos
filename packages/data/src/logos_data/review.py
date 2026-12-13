"""The completion gate shared by Workspace reviews."""

from collections.abc import Iterable
from dataclasses import asdict, dataclass
from typing import Literal

Severity = Literal["high", "medium", "low"]


@dataclass(frozen=True)
class ReviewFinding:
    index: int
    severity: Severity
    purpose: str
    text: str
    evidence: list[str]
    clear_when: str
    blocking: bool
    resolved: bool
    rechecked: bool = False


def open_blockers(findings: Iterable[ReviewFinding]) -> list[dict]:
    """Only unresolved findings that block the selected purpose gate completion."""
    return [asdict(finding) for finding in findings if finding.blocking and not finding.resolved]


def split_review_work(items: list[dict]) -> dict[str, list[dict]]:
    """Unverified Critic feedback asks for a check, while confirmed blockers ask for a fix."""
    return {
        "pending_rechecks": [item for item in items if not item["rechecked"]],
        "open_blockers": [item for item in items if item["rechecked"]],
    }
