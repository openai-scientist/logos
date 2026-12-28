"""A point of an independent review, as every Workspace reads it: its one shape, when it is
settled, what stops a handoff and what asks for an answer; and how a review may end. Each
Workspace keeps the content of its own review and maps what it stored onto ``ReviewFinding``."""

from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Literal

Severity = Literal["high", "medium", "low"]

#: how a review that came to its end may read: ``not_independent`` is no critic model, or the
#: assistant's own, a limitation of what is handed on
ENDED = ("done", "not_independent")
#: the ends that let the work go on: ``unavailable`` is a review that failed, was started again and
#: failed again (``gave_up``), a limitation too, since an outage of its model holds no study
COMPLETE = (*ENDED, "unavailable")
#: how many failures in a row end the wait for a review
ATTEMPTS = 2


def failures(ends: Iterable[str]) -> int:
    """How many attempts failed since the last that ended otherwise; ``ends``, oldest first. One
    ``unavailable`` (no round is left, or an older record) stands for all of them."""
    count = 0
    for end in ends:
        count += {"failed": 1, "unavailable": ATTEMPTS}.get(end, -count)
    return count


def gave_up(failed: int) -> bool:
    """Whether the work goes on without a review that failed ``failed`` times in a row."""
    return failed >= ATTEMPTS


def standing(ends: Iterable[str], changed: bool) -> str | None:
    """How the review of the work stands, for every Workspace: as the last one that came to its end
    (``ENDED``) while the work is what it read; once the work ``changed``, ``stale`` until another
    reads it or was given up (``unavailable``). A failed attempt never hides that one. ``ends``:
    each attempt, oldest first; None when none ran."""
    ends = list(ends)
    read = next((end for end in reversed(ends) if end in ENDED), None)
    if read is not None and not changed:
        return read
    if gave_up(failures(ends)):
        return "unavailable"
    return "stale" if read is not None else "failed" if ends else None


@dataclass(frozen=True)
class ReviewFinding:
    """``rule``: the integrity rule the point breaks, if any, and ``clear_when`` what clears it: a
    point with both stops the handoff until it is settled. ``outcome``: the answer it got, None
    before any, ``confirmed`` when the point is right and still there; ``needs``: what repairing a
    confirmed one takes that this work does not have."""

    index: int | str
    text: str
    severity: Severity = "medium"
    purpose: str = ""
    evidence: list[str] = field(default_factory=list)
    clear_when: str = ""
    rule: str | None = None
    outcome: str | None = None
    needs: str = ""

    @property
    def blocking(self) -> bool:
        return bool(self.rule and self.clear_when.strip())

    @property
    def rechecked(self) -> bool:
        return self.outcome is not None

    @property
    def resolved(self) -> bool:
        """Repaired, shown wrong, or right but beyond this work, which makes it a limitation."""
        return self.rechecked and (self.outcome != "confirmed" or bool(self.needs.strip()))

    @property
    def stops(self) -> bool:
        return self.blocking and not self.resolved

    @property
    def weighty(self) -> bool:
        """It blocks, or it could change the answer of the study."""
        return self.blocking or self.severity == "high"

    @property
    def asks(self) -> bool:
        """Whether the assistant owes it work: an answer, or the repair of what it confirmed. Any
        other point travels as a limitation with nothing asked."""
        return self.weighty and not self.resolved


def open_blockers(findings: Iterable[ReviewFinding]) -> list[dict]:
    """The points that stop the handoff, as the screen and the refusals read them."""
    return [
        {
            "index": f.index,
            "severity": f.severity,
            "purpose": f.purpose,
            "text": f.text,
            "evidence": f.evidence,
            "clear_when": f.clear_when,
            "blocking": f.blocking,
            "resolved": f.resolved,
            "rechecked": f.rechecked,
        }
        for f in findings
        if f.stops
    ]


def split_review_work(items: list[dict]) -> dict[str, list[dict]]:
    """Unverified Critic feedback asks for a check, while confirmed blockers ask for a fix."""
    return {
        "pending_rechecks": [item for item in items if not item["rechecked"]],
        "open_blockers": [item for item in items if item["rechecked"]],
    }
