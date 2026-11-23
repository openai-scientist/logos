"""The contract items: the estimand of each hypothesis, a program with a golden output on the twin,
and the lock. One check per item, each over the workspace only.

These are the only parts the lock waits for; the researcher's approval is the lock itself. Every
other part of the plan that code did not make or could not make (a protocol, a causal diagram, a
margin, a diagnosis, robustness, forecasts, an answer of the researcher) is a named gap of the
design (``workbench.state``): the plan, the lock question and the result state it as a limit, and
none blocks the lock. A check never reads a table or a setting; a reason names the hypothesis."""

from __future__ import annotations

from logos_engine.harness import CheckResult, ContractItem, ContractOutcome, Workspace
from logos_engine.i18n.catalog import NOT_LOCKED

from logos_experiment_design.plan import assemble, current_diagnosis, lock_for
from logos_experiment_design.report.render import render_hash, render_sap
from logos_experiment_design.tools.estimands import estimand_problems
from logos_experiment_design.tools.own_question import OWN_QUESTIONS
from logos_experiment_design.workbench.task import lock_task
from logos_experiment_design.workspace import (
    SPLIT_CHOICE,
    hypotheses_of,
    mapping,
    split_choice_of,
)

_SHOWN = 3


def _red(problems: list[str]) -> CheckResult:
    if not problems:
        return CheckResult(True)
    more = f"; and {len(problems) - _SHOWN} more" if len(problems) > _SHOWN else ""
    return CheckResult(False, "; ".join(problems[:_SHOWN]) + more)


def estimands_problems(ws: Workspace) -> list[str]:
    """Each hypothesis has an estimand that names its own exposure, outcome and contrast."""
    stored = mapping(ws, "estimands")
    return [
        p for h in hypotheses_of(ws) for p in estimand_problems(ws, h["id"], stored.get(h["id"]))
    ]


def programs_problems(ws: Workspace) -> list[str]:
    """Each hypothesis has a program the registry accepts for its columns, and the program has a
    golden output on the twin: the program computes, so the lock commits a computation."""
    # the build imports the tools, which import this module: read it at call time
    from logos_experiment_design.workbench.build import program_problems  # noqa: PLC0415

    found: list[str] = []
    for h in hypotheses_of(ws):
        hid = h["id"]
        program = mapping(ws, "programs").get(hid)
        if program is None:
            found.append(f"{hid}: it has no program")
            continue
        found += program_problems(ws, hid, program)[0]
        diagnosis = current_diagnosis(ws, hid)
        if diagnosis is None or not (diagnosis.get("golden") or {}).get("sha256"):
            found.append(f"{hid}: the program has no golden output on the twin")
    return found


def split_problems(ws: Workspace) -> list[str]:
    """The researcher chose to collect more data first: the plan waits for a new version of the
    file, which starts a new run. It is a pause for the researcher, never a failure."""
    from logos_experiment_design.tools.split_choice import (  # noqa: PLC0415
        split_question_due,
    )

    choice = split_choice_of(ws)
    if not choice and split_question_due(ws):
        return [
            "the researcher looked at the data or the confirmation part is too small to test the "
            "claim, so the split question must be answered (choose_split asks it) before the lock"
        ]
    if choice.get("option") != "collect_more":
        return []
    return [
        "you chose to collect more data first; send a new version of the file to start the "
        "design again, and until then nothing is locked"
    ]


def split_task(ws: Workspace) -> str:
    if not split_choice_of(ws):
        return (
            "The researcher must say what the split does before the lock. Call choose_split: it "
            "asks them, and you pass no text. Do nothing else."
        )
    return (
        "The researcher chose to collect more data first, and no step of this stage can change "
        "that. Call cannot_repair with the reason: the researcher chose to collect more data "
        "first. Do nothing else."
    )


def check_split(ws: Workspace) -> CheckResult:
    return _red(split_problems(ws))


def check_estimands(ws: Workspace) -> CheckResult:
    return _red(estimands_problems(ws))


def check_programs(ws: Workspace) -> CheckResult:
    return _red(programs_problems(ws))


def render_hashes(ws: Workspace) -> dict[str, str]:
    # ``sap_sha256`` is a stored name; it covers the bytes of exp_plan.md
    return {"sap_sha256": render_hash(render_sap(assemble(ws)))}


READY = "the plan is ready; lock_plan locks it with the researcher's approval"
LOCK_ACTION = "experiment_design.lock_plan"


def lock_give_up_refusal(ws: Workspace) -> str:
    """Why the agent may not give the lock up: the plan is ready and the researcher has not been
    asked to lock it in this stage. A gap that stays open is a limit the plan states, and the
    researcher decides on it at the lock; it is no reason to end without asking them. Empty once
    they answered a question the agent put in its own words (they may have said the design should
    not be locked), or while the plan is not ready.

    A lock that no longer matches the plan is not given up either: the stage would end with no
    lock to hand on. The refusal names why it is stale and the two ways on, lock_plan (asks the
    researcher to lock the plan as it stands) or reopen_lock. A decline of the researcher does
    not lift it: they may refuse the lock, and the stage stays at the lock question."""
    found = check_lock(ws)
    if ws.get("lock") is not None and not found.ok:
        return found.reason
    if found.reason != READY:
        return ""
    if any(e.get("status") == "answered" for e in ws.get(OWN_QUESTIONS) or []):
        return ""
    return (
        "the plan can be locked as it stands: call lock_plan, which asks the researcher. A gap "
        "that stays open does not stop the lock; the plan and the result state it as a limit, "
        "and the researcher decides whether that is acceptable"
    )


def check_lock(ws: Workspace) -> CheckResult:
    stored = ws.get("lock")
    if stored is None:
        if others := unmet(ws):
            return CheckResult(False, "it waits for " + "; ".join(others[:_SHOWN]))
        return CheckResult(False, READY)
    plan = assemble(ws)
    expected = lock_for(ws, plan, stored["locked_by"], stored["locked_at"])
    for field in (
        "spec_hash",
        "program_hash",
        "golden_outputs_hash",
        "snapshot_version",
        "split_digest",
    ):
        if getattr(expected, field) != stored[field]:
            return CheckResult(False, _stale(f"{field} differs"))
    if [f.model_dump(mode="json") for f in expected.forecasts] != (stored.get("forecasts") or []):
        return CheckResult(False, _stale("forecasts differ"))
    if expected.student_forecasts != (stored.get("student_forecasts") or {}):
        return CheckResult(False, _stale("your forecasts differ"))
    if mapping(ws, "lock_renders") != render_hashes(ws):
        return CheckResult(False, _stale("a render differs"))
    return CheckResult(True)


def lock_at_task_end(ws: Workspace):
    """The lock question, put by code when the task of the lock ends with no valid lock: the
    plan is ready to lock, or a lock is stored that no longer matches it. Nothing is asked while
    the plan waits for another item."""
    from logos_experiment_design.tools.lock import LockArgs

    found = check_lock(ws)
    if found.ok or (ws.get("lock") is None and found.reason != READY):
        return None
    return "lock_plan", LockArgs()


def _stale(what: str) -> str:
    return (
        f"the lock does not match the plan: {what}. The plan changed after the researcher locked "
        "it, so the lock commits nothing: lock_plan asks them to lock the plan as it stands, or "
        "reopen_lock asks them to reopen it so the plan can change first"
    )


def locked(ws: Workspace) -> bool:
    """Whether the plan is locked and the lock still matches it."""
    return ws.get("lock") is not None and check_lock(ws).ok


def unmet(ws: Workspace) -> list[str]:
    """The first reason of each item but the lock that is not met."""
    return [
        f"{key}: {found[0]}"
        for key, found in (
            ("split", split_problems(ws)),
            ("estimands", estimands_problems(ws)),
            ("programs", programs_problems(ws)),
        )
        if found
    ]


ANALYSIS = "analysis"
#: Items one task owns together, with their goal. The lock stays alone.
OUTCOMES = (
    ContractOutcome(
        ANALYSIS, "each hypothesis has an estimand and a program with a golden output on the twin"
    ),
)
#: The share of the stage budget and the turns of the task of the lock. The task of the lock is the
#: whole design: reading it, the researcher's questions, the power and the lock,
#: about twenty calls that each send the conversation again. It gets the budget of that work.
LOCK_BUDGET_SHARE = 0.6
LOCK_TURNS = 40
CONTRACT = [
    ContractItem(
        "split",
        SPLIT_CHOICE,
        check_split,
        boundary="S2",  # the researcher gave up testing on this data: the stage waits for more
        label="the split",
        if_stuck="The plan stays unlocked until you send a new version of the file.",
        task=split_task,
    ),
    ContractItem("estimands", "estimands", check_estimands, outcome=ANALYSIS),
    ContractItem("programs", "programs", check_programs, ("estimands",), outcome=ANALYSIS),
    ContractItem(
        "lock",
        "lock",
        check_lock,
        ("split", "estimands", "programs"),
        boundary="S4",  # the lock of a plan is the researcher's decision: it never becomes a gap
        give_up_refusal=lock_give_up_refusal,
        at_task_end=lock_at_task_end,
        if_stuck=NOT_LOCKED,
        task=lock_task,
        budget_share=LOCK_BUDGET_SHARE,
        turns=LOCK_TURNS,
    ),
]
