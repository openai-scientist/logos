"""The phases of the Execution Workspace, on the shared phase engine (``logos_data.phase_plan``).

Execution has five phases. Each is a step of carrying out a locked plan that the methods behind it
name, not a screen:

1. Receive: the family Experimental Design handed on, checked before anything runs: every
   Protocol still has its lock hash, the data version is the one they were locked on.
2. Run: every design on its development rows, every split; the code checked against the
   Protocol on the real run as on the dry run, the leakage checklist read again.
3. Confirm: the sealed rows opened once for the whole family, each design that confirms scored
   on them once (the preregistration of secondary data: Van den Akker et al. 2021). A family with
   nothing to confirm skips it, with why.
4. Read: the family read together by the rules written before (Holm across it), each result with
   its level; the researcher writes what they conclude, in their own words (Buçinca et al. 2021:
   the person judges, the tool does not judge for them).
5. Package: what the four Workspaces made, by hash, with the report (Registered Report order)
   and the RO-Crate of the runs.

No tool belongs to one phase: a run that gave no result can be run again wherever that shows, and
the service holds what an integrity rule needs (a frozen result, the sealed rows, a family read).

Code runs, scores, adjusts and labels, and opens the seal as approved with the plan; the researcher
decides it where that approval no longer covers it, records each deviation with its reason, and
writes the conclusions."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any

from logos_data.phase_plan import (
    Exit,
    Output,
    Phase,
    PhasePlan,
    Roles,
    Row,
    check,
    not_applicable,
    passed,
    unknown,
)


@dataclass(frozen=True)
class Progress:
    """What the Execution Workspace's record says, as the phases read it."""

    received: bool = False
    #: the members whose locked Protocol lost its hash, and whether the data could be read
    broken_locks: tuple[str, ...] = ()
    data_readable: bool | None = None
    designs: tuple[str, ...] = ()
    developed: frozenset[str] = frozenset()
    code_failed: tuple[str, ...] = ()
    failed_runs: tuple[str, ...] = ()
    not_computed: tuple[str, ...] = ()
    confirms: tuple[str, ...] = ()
    seal_opened: bool = False
    seal_opened_before: bool = False
    confirmed: frozenset[str] = frozenset()
    read: bool = False
    members: tuple[str, ...] = ()
    concluded: frozenset[str] = frozenset()
    #: how the last independent review of this work ended (None: none ran), its
    #: points that wait for an answer, and the analyses left to the assistant that gave no result
    reviewed: str | None = None
    open_points: tuple[str, ...] = ()
    not_carried_out: tuple[str, ...] = ()
    #: where the record holds what each condition rests on, by the condition's key
    evidence: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    deviations: int = 0
    packaged: bool = False
    stale: tuple[str, ...] = field(default=())


GUIDANCE = (
    "A condition above that is open is the platform's or the researcher's step unless it names "
    "yours."
)

PLAN = PhasePlan(
    name="execution",
    phases=(
        Phase(
            key="receive",
            name="Receive",
            value="Nothing runs on a plan that changed after it was approved, or on other data.",
            roles=Roles(
                code="Reads the handed family, recomputes each lock hash, checks the data version.",
                agent="Explains what was handed on: each design, its rule, its rows, its level.",
                researcher="Reads the plan they are about to carry out.",
            ),
            outputs=(Output("family", "The family", "Every locked design and the data version"),),
            exits=(
                Exit(
                    "handed",
                    "family",
                    "a family of locked designs is pinned",
                    "Accept the approved link from Experimental Design.",
                    minimum=True,
                ),
                Exit(
                    "locks",
                    "family",
                    "every Protocol still has the hash it was locked with",
                    "Return the family to Experimental Design: a plan changed after its lock.",
                    integrity=True,
                    minimum=True,
                ),
                Exit(
                    "data",
                    "family",
                    "the data version is the one the designs were locked on",
                    "The data were withdrawn or changed: ask the data Workspace.",
                    integrity=True,
                    minimum=True,
                ),
            ),  # fmt: skip
        ),
        Phase(
            key="run",
            name="Run",
            value="Every design runs as planned, on every split, with its code checked.",
            roles=Roles(
                code="Runs each design in the sandbox by itself, scores it with the platform's "
                "scorer, checks the code against the Protocol and freezes each result.",
                agent="Looks into the development rows beside the plan; finds the cause of a run "
                "that failed; proposes a deviation, never makes one.",
                researcher="Approves a deviation, with its reason, when one is needed.",
            ),
            outputs=(Output("runs", "The runs", "One frozen result per design"),),
            exits=(
                Exit(
                    "developed",
                    "runs",
                    "every design ran on its development rows",
                    "Start the runs of the designs that have not run.",
                    minimum=True,
                ),
                Exit(
                    "code",
                    "runs",
                    "every run's code does what its Protocol says",
                    "A run that does not do what the plan says is not used: record a deviation "
                    "or return the design.",
                    integrity=True,
                ),
                Exit(
                    "computed",
                    "runs",
                    "every planned result was computed",
                    "What was not computed is carried as a limitation.",
                ),
            ),  # fmt: skip
        ),
        Phase(
            key="confirm",
            name="Confirm",
            value="The claim is tested once, on rows nobody looked at.",
            roles=Roles(
                code="Opens the sealed rows once for the whole family, scores each design that "
                "confirms on them, and records the opening for every Workspace of the project.",
                agent="Starts it as approved with the plan, or says why the researcher is asked.",
                researcher="Approved it with the plan; decides it where something changed since.",
            ),
            outputs=(Output("confirmation", "The confirmation", "One result on the sealed rows"),),
            exits=(
                Exit(
                    "opened_once",
                    "confirmation",
                    "the sealed rows are opened once, for this family",
                    "A seal opened before cannot confirm: the results are leads.",
                    integrity=True,
                ),
                Exit(
                    "confirmed",
                    "confirmation",
                    "every design that confirms was scored on the sealed rows",
                    "Start the final check with execution_final_check, or the researcher does "
                    "where the approval of the plan does not cover it.",
                    minimum=True,
                ),
            ),  # fmt: skip
        ),
        Phase(
            key="read",
            name="Read",
            value="Each result is read by the rule written before it, with the others it is "
            "read with.",
            roles=Roles(
                code="Reads the family once every result is in: the tests behind each rule, "
                "adjusted across the family, each result with its level.",
                agent="Carries out the analyses the plan left to it, looks where the result could "
                "break, sets it beside the papers the question rests on, and drafts a conclusion.",
                researcher="Writes what they conclude for each hypothesis, in their own words.",
            ),
            ask="In one sentence, what does this result show? In another, what does it leave open, "
            "and which check speaks to that?",
            outputs=(
                Output("reading", "The reading", "Each result, its level and its conclusion"),
                Output("conclusions", "The conclusions", "The researcher's own words"),
            ),
            exits=(
                Exit(
                    "read",
                    "reading",
                    "the family was read together",
                    "Read the family once every result is in.",
                    minimum=True,
                ),
                Exit(
                    "planned",
                    "reading",
                    "every analysis the plan asked for beside the main one was carried out",
                    "The assistant carries it out; one left undone is named in the package.",
                ),
                Exit(
                    "reviewed",
                    "reading",
                    "an independent reviewer read the work",
                    "The platform asks for the review by itself; without one the report says so.",
                ),
                Exit(
                    "answered",
                    "conclusions",
                    "every point the review asks about was answered",
                    "The assistant answers it with the reason; the package says how each stands.",
                ),
                Exit(
                    "concluded",
                    "conclusions",
                    "every hypothesis has the researcher's conclusion",
                    "Write what you conclude, in your own words.",
                    minimum=True,
                ),
            ),  # fmt: skip
        ),
        Phase(
            key="package",
            name="Package",
            value="A reader checks every number from the four Workspaces, by hash.",
            roles=Roles(
                code="Assembles the report, the results, the Protocols, the run functions and "
                "the RO-Crate of the runs, with their checksums.",
                agent="Reads the package for what a reader would miss.",
                researcher="Reads the report and hands it on.",
            ),
            outputs=(Output("package", "The package", "The research package with checksums"),),
            exits=(
                Exit(
                    "packaged",
                    "package",
                    "the research package was assembled",
                    "Assemble the package.",
                    minimum=True,
                ),
                Exit(
                    "current",
                    "package",
                    "no product changed since it was handed on",
                    "A stale product is named in the report.",
                ),
            ),  # fmt: skip
        ),
    ),
    by_code=True,
    guidance=GUIDANCE,
)


def rows(p: Progress) -> dict[str, Row]:
    """The state of each exit condition, from the record, with where the record holds it."""
    return {
        key: replace(row, criteria={
            k: replace(c, evidence={**c.evidence, **p.evidence.get(k, {})})
            if c.state in ("pass", "fail") else c
            for k, c in row.criteria.items()
        })
        for key, row in _rows(p).items()
    }  # fmt: skip


def _rows(p: Progress) -> dict[str, Row]:
    missing_dev = [d for d in p.designs if d not in p.developed]
    missing_seal = [d for d in p.confirms if d not in p.confirmed]
    missing_words = [m for m in p.members if m not in p.concluded]
    receive = {
        "handed": check(p.received, "a family is pinned", "no family is pinned yet"),
        "locks": (
            unknown("no family yet")
            if not p.received
            else check(not p.broken_locks, "every lock hash recomputes",
                       f"changed after the lock: {', '.join(p.broken_locks)}")
        ),
        "data": (
            unknown("the data have not been read yet")
            if p.data_readable is None
            else check(p.data_readable, "the data version is readable and unchanged",
                       "the data version cannot be read as locked")
        ),
    }  # fmt: skip
    run = {
        "developed": check(not missing_dev and p.received, "every design ran",
                           f"not run yet: {', '.join(missing_dev) or 'no family'}"),
        "code": check(not p.code_failed, "every run's code matches its Protocol",
                      f"code check failed: {', '.join(p.code_failed)}"),
        "computed": check(not p.not_computed and not p.failed_runs, "every result was computed",
                          f"{len(p.not_computed) + len(p.failed_runs)} result(s) not computed"),
    }  # fmt: skip
    if p.confirms:
        confirm = Row(
            criteria={
                "opened_once": (
                    unknown("the seal is still closed")
                    if not p.seal_opened and not p.seal_opened_before
                    else check(
                        not p.seal_opened_before,
                        "they were opened, once, for this family",
                        "the sealed rows had been opened before",
                    )
                ),
                "confirmed": check(
                    not missing_seal and p.seal_opened,
                    "every design confirmed",
                    ("the sealed rows are open and the platform runs the confirmation; "
                     if p.seal_opened else "the final check has not run; ")
                    + f"not confirmed yet: {', '.join(missing_seal)}",
                ),
            },  # fmt: skip
            started=p.seal_opened,
        )
    else:
        confirm = Row(
            criteria={
                "opened_once": not_applicable("nothing to confirm"),
                "confirmed": not_applicable("nothing to confirm"),
            },  # fmt: skip
            applicable=False,
            why_not="No design of the family confirms on sealed rows: every result is read at "
            "the level its design allows.",
        )
    read = {
        "read": check(p.read, "the family was read", "not read yet"),
        "planned": (
            unknown("the family is not read yet") if not p.read
            else check(not p.not_carried_out, "every planned analysis gave a result",
                       f"no result yet: {', '.join(p.not_carried_out)}")
        ),
        "reviewed": (
            unknown("no review yet") if p.reviewed is None
            else check(p.reviewed == "done", "an independent reviewer read the work",
                       f"the review ended {p.reviewed.replace('_', ' ')}")
        ),
        "answered": (
            unknown("no review yet") if p.reviewed != "done"
            else check(not p.open_points, "every point the review asks about was answered",
                       f"{len(p.open_points)} without an answer: {', '.join(p.open_points)}")
        ),
        "concluded": check(p.read and not missing_words, "every hypothesis has a conclusion",
                           f"no conclusion yet: {', '.join(missing_words) or 'not read'}"),
    }  # fmt: skip
    package = {
        "packaged": check(p.packaged, "the package is assembled", "not assembled yet"),
        "current": (
            unknown("no package yet")
            if not p.packaged
            else check(not p.stale, "every product is as it was handed on",
                       f"changed since: {', '.join(p.stale)}")
        ),
    }  # fmt: skip
    return {
        "receive": Row(criteria=receive, started=p.received),
        "run": Row(criteria=run, started=bool(p.developed or p.failed_runs),
                   counts={"designs": len(p.designs), "ran": len(p.developed)}),
        "confirm": confirm,
        "read": Row(criteria=read, started=p.read),
        "package": Row(criteria=package, started=p.packaged),
    }  # fmt: skip


__all__ = ["PLAN", "Progress", "passed", "rows"]
