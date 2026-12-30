"""Read Experimental Design's six phases from the design family."""

from __future__ import annotations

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
    unknown,
)

from logos_design.critique import points
from logos_design.model import Protocol
from logos_design.problems import Problem
from logos_design.steps import steps

DESIGN_REASONS = {
    "estimand": "State what is estimated and on whom.",
    "columns": "Account for the columns used in the design.",
    "forbidden": "Exclude forbidden and post-prediction columns.",
    "signals": "Include the hypothesis predictors or record why they are excluded.",
    "rows": "Specify the eligible rows and validation scheme.",
    "sealed": "Keep the sealed rows untouched.",
    "configs": "Specify the configurations and comparison plan.",
    "reasons": "Explain the analysis choices, and link a computation (its run id in refs) to the "
    "latest choice of the measure, the arms, the feature sets and why values are missing.",
    "rule": "State the decision rule before seeing results.",
    "power": "Compute the design diagnosis.",
    "sensitivity": "Specify the sensitivity analyses.",
    "rivals": "Account for each rival explanation.",
    "dry_run": "Pass the dry run on the twin; it starts by itself once the plan can run.",
    "aligned": "Build and run the configurations in the plan.",
    "leakage": "Pass the fitted pipeline leakage checks.",
    "own_checked": "Validate each declared method outside the menu.",
    "critiqued": "Have the independent reviewer read what makes the main number.",
    "answered": "Answer each point of the review that asks for a fix; one left open goes with the "
    "plan as a limitation.",
    "no_blocker": "Resolve all blocking critique points.",
    "requests": "Have each request to Data or Question answered; one still open at the lock goes "
    "with the plan as a limitation.",
    "locked": "Have the researcher lock the protocol with a verified hash.",
}

#: what follows when a look read the sealed rows: for an exploration, and for a confirmation
SEEN_EXPLORATION = "The design goes on as an exploration; no confirmation can rest on them."
SEEN_CLEAR = (
    "A confirmation cannot rest on them: set the level to exploration (design_decide, field "
    "level) to go on, or confirm on new rows from the data stage."
)

# A code that can block has one primary owner; a warning fails no exit. The step list also
# accounts for the field of each problem.
PROBLEM_EXIT = {
    "DECISION_INVALID": "configs",
    "COLUMN_UNKNOWN": "columns",
    "DEVIATION_INVALID": "configs",
    "SUBMISSION_NOT_READY": "no_blocker",
    "SCORER_CHANGED": "leakage",
    "DRY_RUN_REQUIRED": "aligned",
    "INPUT_NOT_OFFICIAL": "estimand",
    "VERSION_NOT_SUPPORTED": "sealed",
    "DATA_FACT_MISSING": "rows",
    "COLUMN_FORBIDDEN": "forbidden",
    "CHOICE_NOT_ALLOWED": "configs",
    "SEALED_ROWS_SPENT": "power",
    "DRY_RUN_FAILED": "dry_run",
    "CRITIQUE_BLOCKING": "no_blocker",
    "QUESTION_CHANGED": "no_blocker",
    "CRITIC_NOT_INDEPENDENT": "dry_run",
    "STANDARD_RULE_FIXED": "configs",
    "CHANGED_SINCE_LOADED": "locked",
    "RUN_FUNCTION_MISMATCH": "aligned",
    "FAMILY_READING_FIXED": "configs",
    "SUBGROUP_INVALID": "sensitivity",
    "REVIEW_STALE": "critiqued",
    "REVIEW_REQUIRED": "critiqued",
    "SEALED_HELD": "locked",
    "SEALED_OPENED": "locked",
    "OWN_METHOD_INVALID": "own_checked",
}


#: What each phase is worth to the study, in the words a newcomer reads.
VALUES: dict[str, str] = {
    "estimand": "Says whose difference is measured, at what moment and in which direction, so "
    "that the number answers the question that was asked.",
    "analysis": "Picks a way to compute the answer whose assumptions these data can bear, and "
    "says them.",
    "decision": "Fixes before any result what size would matter and how the answer will be "
    "read, so that the result cannot choose its own rule.",
    "robustness": "Finds what else could give the same result, and runs the checks that would "
    "come out differently if it did.",
    "dry_run": "Runs the whole plan on made-up results, so that a fault shows before the real "
    "ones are seen.",
    "lock": "Has the plan attacked by a reader who did not write it, then fixes it: what "
    "changes later is told as a change.",
}
#: What a newcomer can try before the answer (``Phase.ask``).
ASKS: dict[str, str] = {
    "robustness": "Before a check runs: which rows or which assumption does it change, and is "
    "that what is in doubt? One that leaves those rows in place says nothing about "
    "them.",
}


def _phase(key, name, tools, minimum, additional="", integrity="") -> Phase:
    return Phase(
        key,
        name,
        value=VALUES[key],
        ask=ASKS.get(key, ""),
        roles=Roles(
            code="checks each design against its record",
            agent="prepares the design and explains the evidence",
            researcher="decides what changes the question and approves the plan at the lock",
        ),
        outputs=(Output(key, name, f"{name} evidence for each design"),),
        exits=tuple(
            Exit(
                k,
                key,
                DESIGN_REASONS[k],
                DESIGN_REASONS[k],
                minimum=k in minimum.split(),
                integrity=k in integrity.split(),
            )
            for k in (minimum + " " + additional).split()
        ),  # fmt: skip
        tools=tools,
    )


PLAN = PhasePlan(
    name="design",
    phases=(
        _phase(
            "estimand",
            "Estimand",
            ("design_decide",),
            "estimand columns forbidden",
            "signals",
            "forbidden",
        ),
        _phase(
            "analysis",
            "Analysis",
            ("design_decide", "design_own_method"),
            "rows sealed configs",
            "reasons",
            "sealed",
        ),
        _phase(
            "decision",
            "Decision",
            ("design_decide",),
            "rule",
            "power",
        ),
        _phase("robustness", "Robustness", ("design_decide",), "sensitivity", "rivals"),
        _phase(
            "dry_run",
            "Dry run",
            ("design_write_run_function", "design_dry_run"),
            "dry_run aligned leakage own_checked",
        ),
        _phase(
            "lock",
            "Critique and lock",
            (),
            "critiqued no_blocker locked",
            "answered requests",
            "no_blocker locked",
        ),
    ),  # fmt: skip
)


@dataclass(frozen=True)
class Member:
    """The recorded evidence for one design."""

    id: str
    protocol: Protocol | None = None
    status: str = "proposed"
    problems: tuple[Problem, ...] = ()
    running: bool = False
    sealed: bool | None = None
    #: which looks read the sealed rows, when any did (``DataFacts.sealed_seen``)
    sealed_seen: str = ""
    reasons: bool | None = None
    critiqued: bool | None = None
    locked: bool | None = None
    own_checked: bool | None = None
    evidence: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Progress:
    """The phase evidence for all designs."""

    members: tuple[Member, ...] = ()
    #: Design's requests to Data or Question still without an answer
    open_requests: tuple[str, ...] = ()


def _conditions(member: Member) -> dict[str, bool | None]:
    p = member.protocol
    if p is None:
        return {}
    states = {
        step["step"]: {"done": True, "open": False}.get(step["state"])
        for step in steps(member.status, p, member.problems, member.running)
    }
    dry = p.dry_run
    critique = p.critique if member.critiqued else None
    hypothesis = p.question.hypothesis or {}
    expected = hypothesis.get("columns", ())
    if isinstance(expected, dict):
        expected = expected.get("predictors", ())
    expected = hypothesis.get("predictors", expected) or ()
    excluded = {
        column for rule in p.data.constrained("forbidden_column") for column in rule.columns
    }
    excluded.update(c.name for c in p.data.columns if c.forbidden or c.measured_after_outcome)
    explained = {v.column for v in p.variables if v.use == "excluded" and v.ground.strip()}
    # rows already seen can confirm nothing; an exploration claims no confirmation on them
    sealed = member.sealed or (p.level == "exploration" if member.sealed is False else None)
    conditions = {
        "estimand": states.get("estimand"), "columns": states.get("variables"),
        "forbidden": True, "signals": set(expected) <= set(p.features) | explained | excluded,
        "rows": states.get("rows"), "sealed": sealed, "configs": states.get("analysis"),
        "reasons": member.reasons, "rule": states.get("rule"),
        "power": states.get("power"),
        "sensitivity": states.get("robustness"),
        "rivals": set(p.question.rivals) <= {r.statement for r in p.rivals if r.how.strip()},
        "dry_run": None if dry is None else states.get("dry_run") and dry.twin,
        "aligned": None if dry is None else dry.status in ("passed", "leak"),
        "leakage": None if dry is None else dry.status == "passed"
        and all(item.status != "fail" for item in dry.leakage),
        "own_checked": member.own_checked if member.own_checked is not None
        else not any(c.model.startswith("own:") or any(s.startswith("own:") for s in c.steps)
                     for c in p.matrix),
        "critiqued": member.critiqued,
        "answered": None if critique is None else all(
            not x.asks for x in points(critique)
        ),
        "no_blocker": None if critique is None else all(
            not x.stops for x in points(critique)
        ),
        "locked": member.locked,
    }  # fmt: skip
    for problem in member.problems:
        if not problem.blocking:
            continue
        # No dry-run record is evidence of unfinished work, not a run-function mismatch.
        key = (
            "dry_run"
            if problem.code == "DRY_RUN_REQUIRED" and problem.field == "dry_run"
            else (PROBLEM_EXIT.get(problem.code))
        )
        if key is not None:
            conditions[key] = False
    return conditions


def rows(progress: Progress) -> dict[str, Row]:
    """Report the slowest member for each condition, with the record references and counts."""
    evaluated = [(m, _conditions(m)) for m in progress.members]
    result = {}
    for phase in PLAN.phases:
        members = [
            (m, conditions)
            for m, conditions in evaluated
            if phase.key != "dry_run" or m.protocol is None or m.protocol.question_type != "explore"
        ]
        applicable = phase.key != "dry_run" or bool(members) or not evaluated
        criteria = {}
        counts = {}
        for exit in phase.exits:
            key = exit.key
            values = [conditions.get(key) for _, conditions in members]
            counts[key] = values.count(True)
            if not applicable:
                criterion = not_applicable("Exploration designs do not need a dry run.")
            elif key == "requests" and not progress.members:
                criterion = unknown(DESIGN_REASONS[key])
            elif key == "requests":
                criterion = check(
                    not progress.open_requests,
                    "Every request is answered.",
                    DESIGN_REASONS[key],
                )
                if progress.open_requests:
                    criterion = replace(criterion, evidence={"open": list(progress.open_requests)})
            else:
                criterion = _criterion(key, values)
                # a locked design opened them itself, as it said it would
                seen = [m.sealed_seen for m, _ in members if m.sealed is False and not m.locked]
                if key == "sealed" and any(seen) and criterion.state != "unknown":
                    after = SEEN_EXPLORATION if criterion.state == "pass" else SEEN_CLEAR
                    criterion = replace(criterion, why=f"{next(filter(None, seen))} {after}")
                relevant = [
                    m
                    for m, conditions in members
                    if conditions.get(key) is {"pass": True, "fail": False}.get(criterion.state)
                ]
                criterion = replace(
                    criterion,
                    evidence={
                        "designs": [m.id for m in relevant],
                        "records": {m.id: m.evidence for m in relevant if m.evidence},
                    },
                )
            criteria[key] = criterion
        result[phase.key] = Row(
            criteria, started=bool(evaluated), applicable=applicable,
            why_not="" if applicable else "Every design serves an exploration question.",
            counts={"designs": len(members), "counts": counts},
        )  # fmt: skip
    return result


def _criterion(key: str, values: list[bool | None]):
    if not values or (False not in values and None in values):
        return unknown(DESIGN_REASONS[key])
    return check(all(values), "Recorded for the whole design family.", DESIGN_REASONS[key])
