"""Read Experimental Design's six phases from the design family."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

from logos_data.phase_plan import Exit, Output, Phase, PhasePlan, Roles, Row, check, na, unknown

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
    "reasons": "Explain the analysis choices and link computations for measured trade-offs.",
    "rule": "State the decision rule before seeing results.",
    "sesoi_by_researcher": "Record the researcher's sourced SESOI or approved delegation.",
    "power": "Compute the design diagnosis.",
    "ceiling": "Stay at or below the claim ceiling.",
    "sensitivity": "Specify the sensitivity analyses.",
    "rivals": "Account for each rival explanation.",
    "dry_run": "Pass the dry run on the twin.",
    "aligned": "Build and run the configurations in the plan.",
    "leakage": "Pass the fitted pipeline leakage checks.",
    "budget": "Fit the plan within the run budget.",
    "own_checked": "Validate each declared method outside the menu.",
    "critiqued": "Get an independent critique of the current plan.",
    "answered": "Answer each critique point.",
    "no_blocker": "Resolve all blocking critique points.",
    "package": "Draft the Design package and have the critic read it.",
    "requests": "Have each request to Data or Question answered, or limited with the researcher.",
    "locked": "Have the researcher lock the protocol with a verified hash.",
}

# A code has one primary owner. The step list also accounts for the field of each problem.
PROBLEM_EXIT = {
    "BR-ED-01": "estimand", "BR-ED-02": "estimand", "BR-ED-03": "configs",
    "BR-ED-04": "rule", "BR-ED-05": "columns", "BR-ED-08": "leakage",
    "BR-ED-10": "configs", "BR-ED-11": "no_blocker", "BR-ED-12": "locked",
    "BR-ED-13": "sealed", "BR-ED-15": "rows", "BR-ED-16": "leakage",
    "BR-ED-17": "aligned", "BR-ED-18": "budget", "BR-ED-20": "locked",
    "EX-ED-01": "estimand", "EX-ED-02": "sealed", "EX-ED-03": "rows",
    "EX-ED-04": "forbidden", "EX-ED-05": "configs", "EX-ED-06": "ceiling",
    "EX-ED-07": "power", "EX-ED-08": "sesoi_by_researcher", "EX-ED-09": "power",
    "EX-ED-11": "configs", "EX-ED-12": "dry_run", "EX-ED-13": "budget",
    "EX-ED-14": "no_blocker", "EX-ED-15": "dry_run", "EX-ED-17": "locked",
    "EX-ED-19": "configs", "EX-ED-21": "locked", "EX-ED-23": "dry_run",
    "EX-ED-24": "aligned", "EX-ED-26": "estimand", "EX-ED-27": "columns",
    "EX-ED-28": "power", "EX-ED-29": "rule", "EX-ED-30": "sensitivity",
    "EX-ED-32": "configs", "EX-ED-33": "sensitivity", "EX-ED-34": "sensitivity",
    "EX-ED-35": "power", "EX-ED-36": "sensitivity", "EX-ED-37": "configs",
    "REVIEW_STALE": "critiqued", "EX-ED-38": "own_checked",
}  # fmt: skip


def _phase(key, name, tools, minimum, additional="", integrity="") -> Phase:
    return Phase(
        key,
        name,
        value=f"Complete the {name.lower()} evidence for the design family.",
        roles=Roles(
            code="checks each design against its record",
            agent="prepares the design and explains the evidence",
            researcher="approves choices and phase moves",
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
            "rule sesoi_by_researcher ceiling",
            "power",
            "sesoi_by_researcher",
        ),
        _phase("robustness", "Robustness", ("design_decide",), "sensitivity", "rivals"),
        _phase(
            "dry_run",
            "Dry run",
            ("design_write_run_function", "design_dry_run"),
            "dry_run aligned leakage own_checked",
            "budget",
            "aligned leakage own_checked",
        ),
        _phase(
            "lock",
            "Critique and lock",
            (),
            "critiqued answered no_blocker requests locked",
            "package",
            "no_blocker requests locked",
        ),
    ),  # fmt: skip
    open_with_reasons=True,
    no_empty=True,
    by_code=False,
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
    sesoi_by_researcher: bool | None = None
    reasons: bool | None = None
    critiqued: bool | None = None
    locked: bool | None = None
    own_checked: bool | None = None
    evidence: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Progress:
    """The phase evidence for all designs and their workspace package."""

    members: tuple[Member, ...] = ()
    package: bool | None = None
    package_id: str | None = None
    #: Design's requests to Data or Question with neither an answer nor a limitation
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
    conditions = {
        "estimand": states.get("S1"), "columns": states.get("S2"),
        "forbidden": True, "signals": set(expected) <= set(p.features) | explained | excluded,
        "rows": states.get("S3"), "sealed": member.sealed, "configs": states.get("S4"),
        "reasons": member.reasons, "rule": states.get("S5"),
        "sesoi_by_researcher": member.sesoi_by_researcher, "power": states.get("S6"),
        "ceiling": p.level == "exploration" or p.ceiling.level == "confirmation",
        "sensitivity": states.get("S7"),
        "rivals": set(p.question.rivals) <= {r.statement for r in p.rivals if r.how.strip()},
        "dry_run": None if dry is None else states.get("S8") and dry.twin,
        "aligned": None if dry is None else dry.status in ("passed", "leak"),
        "leakage": None if dry is None else dry.status == "passed"
        and all(item.status != "fail" for item in dry.leakage),
        "budget": None if dry is None else not dry.over_budget,
        "own_checked": member.own_checked if member.own_checked is not None
        else not any(c.model.startswith("own:") or any(s.startswith("own:") for s in c.steps)
                     for c in p.matrix),
        "critiqued": member.critiqued,
        "answered": None if critique is None else all(
            i.verdict == "pass" or i.resolution is not None for i in critique.items
        ),
        "no_blocker": None if critique is None else all(
            not i.blocking or i.resolution == "fixed" for i in critique.items
        ),
        "locked": member.locked,
    }  # fmt: skip
    for problem in member.problems:
        if not problem.blocking:
            continue
        # No dry-run record is evidence of unfinished work, not a run-function mismatch.
        key = (
            "dry_run"
            if problem.code == "BR-ED-17" and problem.field == "dry_run"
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
                criterion = na("Exploration designs do not need a dry run.")
            elif key == "requests" and not progress.members:
                criterion = unknown(DESIGN_REASONS[key])
            elif key == "requests":
                criterion = check(
                    not progress.open_requests,
                    "Every request is answered or limited.",
                    DESIGN_REASONS[key],
                )
                if progress.open_requests:
                    criterion = replace(criterion, evidence={"open": list(progress.open_requests)})
            elif key == "package":
                criterion = _criterion(key, [progress.package])
                if progress.package_id:
                    criterion = replace(criterion, evidence={"id": progress.package_id})
            else:
                criterion = _criterion(key, values)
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
