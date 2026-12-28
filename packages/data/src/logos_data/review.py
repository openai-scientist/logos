"""A point of an independent review, as every Workspace reads it: its one shape, who answers it and
who closes it, how it stands and what stops a handoff; and how a review may end. Each Workspace
keeps the content of its own review and maps what it stored onto ``Point``."""

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field, replace
from typing import Any, Literal, get_args

Severity = Literal["high", "medium", "low"]
#: ``blocks``: it breaks an integrity rule; ``important``: it could change the answer or how far it
#: can be trusted; ``minor``: worth knowing
Level = Literal["blocks", "important", "minor"]
Answer = Literal["fixed", "limit", "disagree"]
#: how an old record answers: a draft or an analysis named the point and said no more
MENTIONED = "mentioned"
#: what gets an answer, told to every assistant that reads a review
ASKED = (
    "Answer the points with ``asks`` (they break an integrity rule or could change the answer) "
    "with answer_review, each with its reason: fixed, limit (it is right and stays, as a "
    "limitation) or disagree; the reviewer may be wrong. A minor one goes in the appendix with "
    "nothing asked."
)
#: how a reviewer writes a point
NOTING = (
    "Record each point with review_point, once: where (the sentence, number or column it is on), "
    "text (what is wrong), harm (what a reader would then believe or decide wrongly), evidence "
    "(the ids it rests on) and level: important when it could change the answer or how far it can "
    "be trusted, minor for anything else worth knowing. A point whose harm you cannot name is no "
    "point. Finding nothing is a valid result."
)
#: what a reviewer is told of the points it already made, and of those answered before this work
AGAIN = (
    "`standing` are the points of the review before that nobody closed, each with its answer: "
    "review_close one when the work as it is now settles it, or bears out the answer; one you "
    "leave still stands, and when you would put it another way (it breaks a rule after all), "
    "review_point with same_as and its id, whole. "
    "Besides these raise only what is new: what `changed` brought in."
)
SETTLED = (
    "`settled` are points an earlier Workspace of this study answered: refer to one where it "
    "matters, never raise it again."
)

#: what a reviewer says of a point, the fields of ``Point`` it writes
SAID = ("where", "text", "harm", "evidence", "important", "rule", "clear_when")
#: who answers a point beside the assistant
PERSON = "the researcher"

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
class Point:
    """One point of a review. ``where``: the sentence, number or column it is on; ``text``: what is
    wrong; ``harm``: what a reader would then believe or decide wrongly; ``evidence``: ids.
    ``rule`` with ``clear_when``: the integrity rule it breaks and what clears it (``blocks``).
    ``answer`` is the author's latest, with its ``reason``; only the reviewer closes: ``closed`` is
    what it said when it read again after that answer (None: nobody did), with ``why``."""

    id: int | str
    text: str
    where: str = ""
    harm: str = ""
    evidence: list[str] = field(default_factory=list)
    important: bool = False
    rule: str | None = None
    clear_when: str = ""
    answer: str | None = None
    reason: str = ""
    by: str = "the assistant"
    closed: bool | None = None
    why: str = ""

    @property
    def level(self) -> Level:
        if self.rule and self.clear_when.strip():
            return "blocks"
        return "important" if self.important else "minor"

    @property
    def waits(self) -> bool:
        """Whether it still waits for an answer: none was given, or it was said to be fixed and the
        reviewer, reading again, found it still there. Nothing is asked of a minor one."""
        if self.level == "minor" or self.closed:
            return False
        return self.answer is None or (self.answer == "fixed" and self.closed is False)

    @property
    def asks(self) -> bool:
        """Whether the assistant owes it: one the person answered is theirs to answer again."""
        return self.waits and (self.answer is None or self.by != PERSON)

    @property
    def stops(self) -> bool:
        return self.level == "blocks" and self.waits

    @property
    def travels(self) -> bool:
        """Whether it goes with the work as a limitation, for every Workspace: its reviewer did not
        close it, whatever was answered, or it is kept as a limit. A work with an appendix of its
        own lists the minor ones there."""
        return not self.closed or self.answer == "limit"

    @property
    def stands(self) -> str:
        """How it stands, in the words every screen and report uses."""
        if self.closed:
            kept = "; kept as a limitation all the same" if self.answer == "limit" else ""
            return "closed by the reviewer" + (f": {self.why}" if self.why else "") + kept
        if self.answer is None and self.level == "minor":
            return "minor: no answer is asked"
        said = {
            None: "no answer",
            "fixed": f"{self.by} says it is fixed",
            "limit": "kept as a limitation",
            "disagree": f"{self.by} disagrees",
            MENTIONED: "mentioned since; how it was handled is not known",
        }[self.answer]
        said += f": {self.reason.rstrip('.')}" if self.reason else ""
        if self.closed is False:
            return f"{said}; the reviewer read it again and it still stands" + (
                f": {self.why}" if self.why else ""
            )
        return said + ("; nobody checked it again" if self.answer == "fixed" else "")

    def row(self) -> dict[str, Any]:
        """It as data, for a screen, a file or a reviewer."""
        return asdict(self) | {"level": self.level, "asks": self.asks, "stands": self.stands}


def _restated(p: Point, now: Mapping[str, Any]) -> Point:
    """``p`` as the reviewer puts it ``now``. What broke a rule still does
    until it is closed, and an answer to a lighter point is none to the heavier one."""
    new = replace(p, **now)
    if p.level == "blocks" != new.level:
        new = replace(new, rule=p.rule, clear_when=p.clear_when)
    levels = get_args(Level)
    if levels.index(new.level) < levels.index(p.level):
        new = replace(new, answer=None, reason="", closed=None)
    return new


def read_again(points: Iterable[Point], checks: Mapping[str, Mapping[str, Any]]) -> list[Point]:
    """``points`` after the reviewer read again. ``checks``: its word on each, by id, with the
    answer and reason it read: an answer given since then is one nobody has read, and opens no
    point it closed."""

    def said(p: Point) -> Point:
        c = checks.get(str(p.id))
        if c is None:
            return p
        new = _restated(p, c["now"]) if "now" in c else p
        if c["closed"]:
            return replace(new, closed=True, why=c["why"])
        if (c["answer"], c["reason"]) != (p.answer, p.reason):
            return new
        return replace(new, closed=False, why="" if "now" in c else c["why"])

    return [said(p) for p in points]


def as_it_stands(
    points: Iterable[Point],
    rounds: Iterable[tuple[Mapping[str, Any], Iterable[tuple[int | str, Mapping[str, Any]]]]],
) -> list[Point]:
    """The state of a review, read from its record: its ``points`` as first said and, for each of
    its readings in order, the reviewer's word on those before (``read_again``) and the answers
    given since, by point. Nothing is copied from one reading to the next, so none can lose any."""
    held = {p.id: p for p in points}
    for checks, answers in rounds:
        held = {p.id: p for p in read_again(held.values(), checks)}
        for number, said in answers:
            if number not in held:
                continue
            if not held[number].closed:
                held[number] = replace(held[number], **said, closed=None, why="")
            elif _keeps(said.get("answer"), said.get("by")):
                held[number] = replace(held[number], **said)
    return list(held.values())


def _keeps(answer: str | None, by: str | None) -> bool:
    """The one answer a closed point takes: the person keeps it as a limitation all the same."""
    return answer == "limit" and by == PERSON


def answerable(points: Iterable[Point], number: int | str, answer: str, *, by_agent: bool) -> None:
    """Whether point ``number`` takes ``answer``, for every Workspace: one that stands does, a
    closed one only the person's wish to keep it as a limitation, and the person's answer stands
    over the assistant's. ``ValueError`` says why not."""
    kept = _keeps(answer, None if by_agent else PERSON)
    held = {p.id: p for p in points if kept or not p.closed}
    if number not in held:
        stand = ", ".join(map(str, held)) or "none"
        raise ValueError(f"no standing point {number}: one of {stand}")
    if by_agent and held[number].answer and held[number].by == PERSON:
        raise ValueError("the researcher answered this point, and their answer stands")


def open_blockers(points: Iterable[Point]) -> list[dict]:
    """The points that stop the handoff, as the screen and the refusals read them."""
    return [p.row() for p in points if p.stops]


def counts(points: Iterable[Point]) -> str:
    """The points in one line, for whoever approves the work; empty when there is none."""
    points = list(points)
    asked = [p for p in points if p.level != "minor"]
    states = Counter(
        ("fixed and confirmed" if p.answer in (None, "fixed") else "closed by the reviewer")
        if p.closed
        else {
            None: "with no answer",
            "fixed": "said to be fixed and not found so" if p.closed is False
            else "said to be fixed, not checked again",
            "limit": "kept as a limitation",
            "disagree": "the assistant disagrees with",
            MENTIONED: "mentioned since, how it was handled is not known",
        }[p.answer]
        for p in asked
    )  # fmt: skip
    said = []
    if asked:
        said.append(
            f"{len(asked)} important point{'s' * (len(asked) > 1)}: "
            + ", ".join(f"{n} {state}" for state, n in states.items())
        )
    if minor := len(points) - len(asked):
        said.append(f"{minor} minor one{'s' * (minor > 1)} in the appendix")
    return "; ".join(said)
