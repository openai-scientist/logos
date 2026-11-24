"""The contract items: one check per item, each over the workspace only.

A check never reads a table or the Platform's settings. It compares what the prelude and the tools
stored with what the plan implies; a cap of the run (the checks the settings allow) is a fact the
prelude copied into the workspace, read through ``limits_of(ws)``. A reason names the program or
the hypothesis and says which tool repairs it, or that only the researcher can. An item that does
not apply to the run passes on its own."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

from logos_engine.harness import CheckResult, ContractItem, Workspace

from logos_execution import handoff, programs, tree
from logos_execution.tools import acceptance, choose
from logos_execution.tools.interpret import NoArgs, check_interpretation
from logos_execution.workspace import all_rows_chosen, limits_of, listing, mapping, plan_of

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
    calls ``request_unseal``, after any blind check or amendment. Either way the tool asks the
    researcher before it opens anything."""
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
    ContractItem(
        "packaging",
        "candidates",
        check_packaging,
        requires=("verdicts", "replication"),
    ),
    ContractItem("replicator", "replicator", check_replicator, requires=("unseal",), boundary="S5"),
    ContractItem(
        "interpretation",
        "interpretation",
        check_interpretation,
        requires=("verdicts", "replication"),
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
        if tree.explore_round(ws):
            return CheckResult(
                True, "an explore round computes no confirmatory result", not_applicable=True
            )
        return check(ws)

    return checked


#: The turns and the share of the stage budget of the task that grows the tree and the task that
#: proposes the findings. The tree is the main work of an explore round: each grow_tree call runs
#: nodes on the runner and the Engineer reads the tree between calls.
TREE_TURNS, TREE_BUDGET_SHARE = 40, 0.6
CHOICE_TURNS = 12

TREE_TASK = (
    "Grow the experiment tree of this explore round and steer it, then propose the findings to "
    "confirm. The rows are the exploration rows only, and nothing is unsealed. grow_tree makes "
    "the nodes a few at a time: read the object tree between calls and choose the next stage, "
    "your own directions for the explore stage (a subgroup, a modifier, another outcome, each "
    "for a scientific reason from the plan and the column meanings) and when more nodes would "
    "not help. Code writes and runs every node, counts every test and adjusts p over the whole "
    "tree. Code ranks a hypothesis's approaches by held-out prediction error, not by the "
    "estimate: do not steer "
    "toward a larger effect or a smaller p, because the winner of many tries is optimistic. A "
    "stage you leave unfinished, or a direction that failed, is a limit the package states, not "
    "a defect to remove. When the tree has ended, choose_findings puts your proposal of 0 to 2 "
    "findings to the researcher."
)

CHOICE_TASK = (
    "Propose which of the kept findings of the tree, 0 to 2, are worth confirming on the sealed "
    "rows, and say why, with choose_findings. The researcher approves your proposal or changes "
    "it, and their choice sets what the next round locks. Read the object tree first: weigh what "
    "each finding rests on (the held-out fit of its approach, the p adjusted over every "
    "direction tried, the question the plan asked) and what the search could not show. Do not "
    "propose a finding for the size of its effect or the smallness of its p. Propose none when "
    "no finding is worth the sealed rows: that is a result of the round."
)


def check_tree(ws: Workspace) -> CheckResult:
    """The experiment tree of an explore round: the Engineer grows it with grow_tree, so it is red
    until the tree ended (its last stage finished, or the Engineer ended it)."""
    if not tree.explore_round(ws):
        return CheckResult(True, "a confirm round has no experiment tree", not_applicable=True)
    if not tree.ended(ws):
        return CheckResult(False, "the experiment tree has not ended; grow it with grow_tree")
    return CheckResult(True)


#: The investigation form of the two tasks (setting ``outcome_tasks``): an objective with the
#: evidence boundary and the tools, no tree to fill.
INQUIRY_TASK = (
    "Investigate what bears on the claim of this plan, on the exploration rows only: nothing is "
    "unsealed and no sealed row is read. Read the plan's open rivals and stated limits, the "
    "researcher's concerns, and the tree for results that are unexpected or unstable. Then "
    "choose the experiments that carry the most information with grow_tree: a sensitivity "
    "analysis, an alternative specification, a subgroup or modifier the plan and the column "
    "meanings allow, an earlier measurement of a column as a sensitivity when the researcher's "
    "timing allows it (never as an adjuster of the main analysis). Give each direction a purpose "
    "(why it bears on the claim) and what result would change the reading. Code proposes forks "
    "of the planned analysis: assess each (keep it, or say it asks a different question and why) "
    "with the forks field; code deletes none and the package reports every fork. "
    "Roles stay as the plan sets them. Do not choose a primary analysis by its p-value or "
    "steer toward a larger effect: the winner of many tries is optimistic. After a few nodes, "
    "say what they showed with the learned field. Stop when more work has low information "
    "value and state that as the reason; there is no tree size to fill. A rival the rows cannot "
    "tell apart, or a direction that failed, is a limit the package states. Then propose the "
    "findings with choose_findings."
)

INQUIRY_CHOICE_TASK = (
    "Propose which distinct inquiries of the round, 0 to 2, are worth confirming on the sealed "
    "rows, and say why, with choose_findings. A second computation of the same estimate is "
    "evidence for it and is shown as such, not as another finding. Weigh what each inquiry "
    "answers about the claim and its open rivals, what it rests on and what the search could "
    "not show. Do not propose a finding for the size of its effect or the smallness of its p. "
    "Propose none when no inquiry is worth the sealed rows."
)


def suggested_directions(ws: Workspace) -> str:
    """The open rivals and the questions of the plan as suggestions, each with its reason. The
    Engineer chooses among them or beyond them and says why."""
    lines = []
    for h in plan_of(ws).hypotheses:
        for rival in h.get("rivals") or []:
            cols = ", ".join(rival.get("columns") or []) or "no measured column"
            lines.append(
                f"- {h['id']}, open rival ({rival.get('kind')}; columns: {cols}): an experiment "
                "that bears on it, or the reason these rows cannot tell it apart."
            )
        question = h.get("statement") or h.get("question")
        if question:
            lines.append(
                f"- {h['id']}, the question as asked ({str(question)[:160]}): which part of it "
                "the planned analysis leaves unanswered."
            )
    if not lines:
        return ""
    return "\nSuggestions only (choose among them or beyond, and say why):\n" + "\n".join(lines)


def tree_task(ws: Workspace) -> str:
    if limits_of(ws).outcome_tasks:
        return INQUIRY_TASK + suggested_directions(ws)
    return TREE_TASK


def choice_task(ws: Workspace) -> str:
    return INQUIRY_CHOICE_TASK if limits_of(ws).outcome_tasks else CHOICE_TASK


def end_unfinished_tree(ws: Workspace) -> bool:
    """When the repair of the tree item ended with the tree still open, the tree ends with the
    stated limit that its stages were not finished, so the choice of findings is not held up."""
    from logos_execution import explore  # explore loads the tools, which load this module

    if tree.ended(ws):
        return False
    explore.end_tree(ws, "the repair of the tree ended before it finished")
    return True


def check_choice(ws: Workspace) -> CheckResult:
    """The end of an explore round: the researcher's choice of 0 to 2 findings to confirm exists
    (``choose_findings``, which puts the Engineer's proposal to them). A choice of none is a
    choice, so the round always ends with one."""
    if not tree.explore_round(ws):
        return CheckResult(True, "a confirm round chooses no findings", not_applicable=True)
    if ws.get(choose.KEY) is None:
        return CheckResult(
            False, "the findings to confirm are not chosen; propose them with choose_findings"
        )
    return CheckResult(True)


CONTRACT = [
    *[replace(item, check=_unless_ended(item.check)) for item in _ITEMS],
    ContractItem(
        "tree",
        "tree",
        check_tree,
        label="the experiment tree",
        task=tree_task,
        turns=TREE_TURNS,
        budget_share=TREE_BUDGET_SHARE,
        last_resort=end_unfinished_tree,
    ),
    ContractItem(
        "choice",
        choose.KEY,
        check_choice,
        requires=("tree",),
        label="the findings to confirm",
        task=choice_task,
        turns=CHOICE_TURNS,
    ),
]


def unmet(ws: Workspace, keys: tuple[str, ...]) -> list[str]:
    """The items of ``keys`` that are not green, with their reasons."""
    by_key = {item.key: item for item in CONTRACT}
    found = []
    for key in keys:
        checked = by_key[key].check(ws)
        if not checked.ok and not checked.not_applicable:
            found.append(f"{key} ({checked.reason})")
    return found
