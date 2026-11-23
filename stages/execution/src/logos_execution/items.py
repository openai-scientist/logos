"""The thirteen contract items: one check per item, each over the workspace only.

A check never reads a table or a setting. It compares what the prelude and the tools stored with
what the plan implies. A reason names the program or the hypothesis and says which tool repairs
it, or that only the researcher can. An item that does not apply to the run passes on its own."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

from logos_engine.harness import CheckResult, ContractItem, Workspace

from logos_execution import exploration, handoff, programs
from logos_execution.data.subgroups import LINEAR_FAMILIES
from logos_execution.tools import acceptance
from logos_execution.tools.interpret import NoArgs, check_interpretation, interpretation_call
from logos_execution.workspace import all_rows_chosen, listing, mapping, plan_of

_SHOWN = 3


def _red(problems: list[str]) -> CheckResult:
    if not problems:
        return CheckResult(True)
    more = f"; and {len(problems) - _SHOWN} more" if len(problems) > _SHOWN else ""
    return CheckResult(False, "; ".join(problems[:_SHOWN]) + more)


def _slots(ws: Workspace, kinds: tuple[str, ...]) -> list[programs.Slot]:
    return [s for s in programs.slots(plan_of(ws)) if s.kind in kinds]


def check_lock(ws: Workspace) -> CheckResult:
    problems = ws.get("lock_check")
    if problems is None:
        return CheckResult(False, "the lock check has not run")
    return _red(list(problems))


def check_rehearsal(ws: Workspace) -> CheckResult:
    entries = ws.get("rehearsal") or []
    if entries and ws.get("blind_fallback") and not ws.get("lock_check"):
        return CheckResult(True, "a difference is a named gap: " + str(ws.get("blind_fallback")))
    if not entries:
        reason = mapping(ws, "skipped").get("rehearsal") or "the rehearsal has not run"
        return CheckResult(False, reason)
    return _red(
        [
            f"{e['hypothesis_id']}: {e['problem'] or 'the answer or the golden output differs'}"
            for e in entries
            if not (e["answer_equal"] and e["golden_equal"])
        ]
    )


def check_dry_run(ws: Workspace) -> CheckResult:
    runs = mapping(ws, "dry_runs")
    missing = [
        s.entry_id
        for s in _slots(ws, (programs.MAIN, programs.FORK, programs.NEGATIVE_CONTROL))
        if s.entry_id not in runs
    ]
    if missing:
        reason = mapping(ws, "skipped").get("dry_runs")
        return CheckResult(False, reason or f"no dry run of {', '.join(missing)}")
    return CheckResult(True)


def _receipt_problems(ws: Workspace, kinds: tuple[str, ...]) -> list[str]:
    envelope = mapping(ws, "envelope")
    found: list[str] = []
    for slot in _slots(ws, kinds):
        entry = envelope.get(slot.entry_id)
        if entry is None:
            found.append(
                f"{slot.entry_id} has no receipt: "
                + (mapping(ws, "skipped").get("envelope") or "it was not posted")
            )
        elif "error" in entry:
            found.append(f"{slot.entry_id} failed: {entry['error']}; call rerun_program")
    return found


def check_confirmatory(ws: Workspace) -> CheckResult:
    return _red(_receipt_problems(ws, (programs.MAIN,)))


def check_robustness(ws: Workspace) -> CheckResult:
    return _red(_receipt_problems(ws, (programs.FORK, programs.NEGATIVE_CONTROL)))


def check_unseal(ws: Workspace) -> CheckResult:
    if ws.get("unseal") is None:
        return CheckResult(False, "the results are sealed; call request_unseal")
    return CheckResult(True)


def unseal_call(ws: Workspace) -> tuple[str, NoArgs] | None:
    """The call that opens the results of a plan with no confirmation part, once its programs are
    posted; None for a plan that holds a confirmation part, whose results open when the agent
    calls ``request_unseal`` (no researcher answer is asked), after any blind check or amendment."""
    if ws.get("unseal") is not None or ws.get("blind_end") or not all_rows_chosen(ws):
        return None
    if unmet(ws, ("lock", "confirmatory")):
        return None
    return "request_unseal", NoArgs()


def check_verdicts(ws: Workspace) -> CheckResult:
    judged = {v["experiment_id"] for v in listing(ws, "verdicts")}
    return _red(
        [
            f"{s.hypothesis_id} has no verdict"
            for s in _slots(ws, (programs.MAIN,))
            if s.entry_id not in judged
        ]
    )


def check_replication(ws: Workspace) -> CheckResult:
    wanted = (plan_of(ws).external_validation or {}).keys()
    if not wanted:
        return CheckResult(True, "the plan names no external validation", not_applicable=True)
    done = mapping(ws, "replication")
    return _red(
        [
            f"{hid} has neither a validation result nor a recorded reason"
            for hid in wanted
            if not (done.get(hid) or {}).get("result") and not (done.get(hid) or {}).get("reason")
        ]
    )


def check_exploration(ws: Workspace) -> CheckResult:
    scanned = {f.value for f in LINEAR_FAMILIES}
    if not any((h["program"].get("family") or "") in scanned for h in plan_of(ws).hypotheses):
        return CheckResult(
            True,
            "no main program uses a family the subgroup scan accepts ("
            + ", ".join(sorted(scanned))
            + ")",
            not_applicable=True,
        )
    ledger = listing(ws, "ledger")
    stopped = exploration.stop_reason(ws)
    problems: list[str] = []
    if (missing := exploration.unscanned(ws)) and not stopped:
        problems.append(
            "hypotheses "
            + ", ".join(missing)
            + " have no procedure yet; call explore with each (no modifiers scans every "
            "categorical covariate of its main program)"
        )
    open_entries = [i for i in exploration.surprising(ledger) if i not in exploration.decided(ws)]
    if open_entries:
        problems.append(
            "ledger entries "
            + ", ".join(str(i) for i in open_entries)
            + " passed their noise bar and have no candidate or reason; call propose_candidate or "
            "set_aside"
        )
    unconfirmed = [
        c["id"] for c in mapping(ws, "candidates").get("cards", []) if c.get("confirmation") is None
    ]
    if unconfirmed:
        problems.append(
            "candidates " + ", ".join(unconfirmed) + " have no tier; call confirm_candidates"
        )
    return _red(problems)


def check_packaging(ws: Workspace) -> CheckResult:
    if ws.get("unseal") is None:
        return CheckResult(False, "the results are sealed")
    try:
        handoff.build_bundle(ws)
        handoff.build_records(ws)
    except (ValueError, KeyError) as error:
        return CheckResult(False, f"the bundle does not build: {type(error).__name__}: {error}")
    return CheckResult(True)


def check_replicator(ws: Workspace) -> CheckResult:
    report = ws.get("replicator")
    if report is None:
        return CheckResult(False, "the replicator has not run")
    if not report["all_equal"]:
        different = [e["entry_id"] for e in report["entries"] if not e["equal"]]
        return CheckResult(False, "the rerun differs from the envelope for " + ", ".join(different))
    return CheckResult(True)


def check_claim_acceptance(ws: Workspace) -> CheckResult:
    if ws.get("verdicts") is None:
        return CheckResult(False, "the claims are not judged yet, so none can be accepted")
    return _red(
        [
            f"{hid} has no accepted claim: the researcher accepts it with one sentence of their "
            "own words (accept_claim)"
            for hid in acceptance.open_hypotheses(ws)
        ]
    )


def claim_acceptance_call(ws: Workspace):
    """The question for the first claim that is still open; code asks it, the researcher answers."""
    if not (open_ := acceptance.open_hypotheses(ws)):
        return None
    return acceptance.TOOL, acceptance.AcceptArgs(hypothesis_id=open_[0])


_ITEMS = [
    ContractItem("lock", "lock_check", check_lock, boundary="S2"),
    ContractItem("rehearsal", "rehearsal", check_rehearsal, requires=("lock",)),
    ContractItem("dry_run", "dry_runs", check_dry_run, requires=("rehearsal",)),
    ContractItem(
        "confirmatory", "envelope", check_confirmatory, requires=("dry_run",), boundary="S1"
    ),
    ContractItem("robustness", "envelope", check_robustness, requires=("dry_run",)),
    ContractItem(
        "unseal",
        "unseal",
        check_unseal,
        requires=("lock", "rehearsal", "confirmatory", "robustness"),
        boundary="S2",
        by_code=unseal_call,
    ),
    ContractItem("verdicts", "verdicts", check_verdicts, requires=("unseal",)),
    ContractItem("replication", "replication", check_replication, requires=("unseal",)),
    ContractItem("exploration", "ledger", check_exploration, requires=("unseal",)),
    ContractItem(
        "packaging",
        "candidates",
        check_packaging,
        requires=("verdicts", "replication", "exploration"),
    ),
    ContractItem("replicator", "replicator", check_replicator, requires=("unseal",), boundary="S5"),
    ContractItem(
        "interpretation",
        "interpretation",
        check_interpretation,
        requires=("verdicts", "replication", "exploration"),
        by_code=interpretation_call,
    ),
    ContractItem(
        "claim_acceptance",
        "claim_acceptances",
        check_claim_acceptance,
        requires=("verdicts", "interpretation"),
        by_code=claim_acceptance_call,
        boundary="S4",
        label="the acceptance of the final claims",
        if_stuck="No one has accepted the claim as final. The verdict and the assessment stand as "
        "code computed them, and the report says the claim is still open.",
    ),
]


def _unless_ended(check: Callable[[Workspace], CheckResult]) -> Callable[[Workspace], CheckResult]:
    """A run that ended before the unseal repairs nothing: no item applies, and no tool may post."""

    def checked(ws: Workspace) -> CheckResult:
        if ws.get("blind_end"):
            return CheckResult(True, "the run ended before the unseal", not_applicable=True)
        return check(ws)

    return checked


CONTRACT = [replace(item, check=_unless_ended(item.check)) for item in _ITEMS]


def unmet(ws: Workspace, keys: tuple[str, ...]) -> list[str]:
    """The items of ``keys`` that are not green, with their reasons."""
    by_key = {item.key: item for item in CONTRACT}
    found = []
    for key in keys:
        checked = by_key[key].check(ws)
        if not checked.ok and not checked.not_applicable:
            found.append(f"{key} ({checked.reason})")
    return found
