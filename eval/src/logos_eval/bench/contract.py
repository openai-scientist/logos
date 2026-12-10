"""What a suite gives the runner.

``run`` writes everything the platform returned into a folder; ``project`` reads that folder alone,
so a change of the projection or of the scorer costs no model call. ``score`` returns::

    {"outcome": "package" | "no_package" | "crashed" | "timeout",
     "audit": {...},                  # the evidence of the hard gates, see ``gates``
     "errors": [{"name", "claim", "detail"}],   # every named error of the scorers
     "confirmed": {claim type: {"confirmed": n, "false": n}},
     "criteria": [{"id", "status", "expected", "actual"}],   # ``required``: detection needs it;
                                                             # ``advisory``: a miss fails nothing
     "software": {...},               # ``trust.score.software``
     "detail": {...}}                 # what the suite's own scorer said

A case is one situation: its repeats measure stability and never add to the sample."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

Json = dict[str, Any]
TIERS = ("small", "medium", "large")
#: how a situation stands to the rate it counts for: nothing is there to confirm, something is,
#: or the truth is known in part only (real data)
NOTHING, SOMETHING, PARTIAL = "nothing", "something", "partial"
GROUPS = (NOTHING, SOMETHING, PARTIAL)
FINISHED = ("package", "no_package")
OUTCOMES = (*FINISHED, "crashed", "timeout")
#: a criterion nobody could judge is never a pass nor a fail
PASS, FAIL, UNKNOWN, NOT_APPLICABLE = "pass", "fail", "unknown", "not_applicable"
STATUSES = (PASS, FAIL, UNKNOWN, NOT_APPLICABLE)


class BenchRefused(Exception):
    """The run may not start, and why; nothing was spent."""


@dataclass(frozen=True)
class Case:
    id: str
    group: str
    dataset: str
    held_out: bool = False
    #: a stratum reported apart, such as how strong the planted faults are
    stratum: str = ""
    payload: Mapping[str, Any] = field(default_factory=dict, hash=False)


@dataclass(frozen=True)
class RunContext:
    folder: Path
    repeat: int
    fake: bool


class Suite(Protocol):
    name: str
    #: the writes the harness may make, each one something a person does in the product
    human_actions: frozenset[str]
    #: report item ("study_record", "tool_trace") -> file of the raw folder that holds it
    traces: Mapping[str, str]

    def cases(self, tier: str) -> list[Case]: ...

    def hashes(self, tier: str) -> dict[str, str]:
        """sha256 of the dataset, scorer, answer key and mapping a result depends on."""
        ...

    def config(self, fake: bool) -> Json:
        """The model and settings of the system under test; no secret."""
        ...

    def run(self, case: Case, context: RunContext) -> None:
        """Write the raw of one repeat into ``context.folder``, which does not exist yet."""
        ...

    def spent(self, folder: Path) -> float | None:
        """The money of a raw folder, of a run that failed or was cut off too; None when the
        folder does not say, and then nothing more is started on a real model."""
        ...

    def project(self, case: Case, folder: Path) -> Json: ...

    def score(self, case: Case, package: Json) -> Json: ...

    def thresholds(self, rows: list[Json], baseline: list[Json] | None) -> list[Json]:
        """The suite's own bars, each {criterion, value, bar, status}; a bar nothing measured
        reads ``not measured``."""
        ...

    def notes(self, tier: str) -> list[str]:
        """What a reader of the report must know of the cases."""
        ...
