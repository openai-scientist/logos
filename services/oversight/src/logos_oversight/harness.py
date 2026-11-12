"""The PI on the harness core: its objects live in a versioned workspace, every tool call is an
action with a level in the permission table, contract items check the proposal and the notes, and
a journal keeps the decision log (a refusal included) in the consultation's folder."""

import hashlib
from collections.abc import Awaitable, Callable
from typing import Any

from logos_contract import ConsultationRequest, NextStepProposal, NoteDraft
from logos_contract.actions import (
    ActionGroup,
    ActionType,
    Level,
    PermissionPolicy,
    Presence,
    Preset,
)
from logos_contract.handoff import NextStepKind
from logos_engine.harness import (
    ActionPipeline,
    Actor,
    Budgets,
    CheckResult,
    ContractItem,
    DecisionEntry,
    ItemState,
    Outcome,
    Verification,
    Workspace,
    bound_workspace,
    effective_level,
    evaluate,
    object_guard,
)
from logos_engine.harness.journal import Journal
from logos_engine.harness.timing import span
from pydantic import ValidationError

from logos_oversight.facts import PiFacts, proposal_refusal, ranking_refusal, unlisted_gaps
from logos_oversight.host import ENGINE_KEY, ConsultationHost
from logos_oversight.notes import MAX_NOTES, note_limit_message, note_problem

PROPOSAL = "proposal"
NOTES = "notes"
RANKING = "next_research_ranking"

PROPOSE = ActionType(name="oversight.propose_next_step", group=ActionGroup.content_judgment)
WRITE_NOTE = ActionType(name="oversight.write_note", group=ActionGroup.content_judgment)
READ_VIEWS = ActionType(name="oversight.read_views", group=ActionGroup.read_compute)
DECIDE = ActionType(name="oversight.decide", group=ActionGroup.content_judgment)
RANK = ActionType(name="oversight.rank_next_research", group=ActionGroup.content_judgment)
PI_ACTIONS = (PROPOSE, WRITE_NOTE, READ_VIEWS, DECIDE, RANK)

#: The PI works alone: no researcher waits for an answer, so no action may ask.
POLICY = PermissionPolicy(presets={ENGINE_KEY: Preset.autopilot}, presence=Presence.away)

REVIEW_TAXONOMY = {"contradicts_fact", "unsupported_step", "vague_reason", "other"}
REVIEW_DUTY = (
    "The object is a proposed next step for the claims it names, with the computed facts it must "
    "agree with under `computed`. Report a finding when the step or its reason contradicts a "
    "computed fact, when the reason does not explain a departure from the computed next step, or "
    "when a known risk misstates an open gap. Do not report wording."
)


def budgets_of(req: ConsultationRequest) -> Budgets:
    """The time limits of one consultation. A model call may take what the request's settings
    allow (``llm_timeout_seconds``, the admin's setting on the Platform); the consultation ends on
    its steps and its tokens, so it sets no limit of its own."""
    return Budgets(call_s=req.settings.llm_timeout_seconds)


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:12]


def _proposal_of(value: Any) -> dict[str, Any] | None:
    return value if isinstance(value, dict) else None


def items(facts: PiFacts) -> list[ContractItem]:
    """The checks a PI decision must pass: the proposal exists, is allowed by the computed facts
    and lists every open blocking gap as a known risk; every note passes the note validator."""

    def present(ws: Workspace) -> CheckResult:
        if not facts.needs_proposal:
            return CheckResult(True, not_applicable=True)
        if _proposal_of(ws.get(PROPOSAL)) is None:
            return CheckResult(False, "no next step is proposed: call propose_next_step first")
        return CheckResult(True)

    def allowed(ws: Workspace) -> CheckResult:
        proposal = _proposal_of(ws.get(PROPOSAL))
        if proposal is None:
            return CheckResult(True, not_applicable=True)
        refusal = proposal_refusal(
            facts,
            proposal.get("claim_keys") or [],
            NextStepKind(proposal["next_step"]),
            str(proposal.get("reason") or ""),
        )
        if refusal is None and proposal.get("question") != facts.question:
            refusal = "the proposal does not name the pinned question"
        return CheckResult(refusal is None, refusal or "")

    def gaps_listed(ws: Workspace) -> CheckResult:
        proposal = _proposal_of(ws.get(PROPOSAL))
        if proposal is None or not facts.blocking_gaps:
            return CheckResult(True, not_applicable=True)
        missing = unlisted_gaps(facts, proposal.get("known_risks") or [])
        if missing:
            return CheckResult(
                False,
                f"open blocking findings {missing} are not listed in `known_risks`: name each "
                "with how the next stage controls it",
            )
        return CheckResult(True)

    def notes_valid(ws: Workspace) -> CheckResult:
        notes = ws.get(NOTES) or []
        for note in notes:
            if problem := note_problem(note["kind"], note["text"], facts):
                return CheckResult(False, problem)
        return CheckResult(True, not_applicable=not notes)

    return [
        ContractItem("proposal_present", PROPOSAL, present),
        ContractItem("proposal_allowed", PROPOSAL, allowed, requires=("proposal_present",)),
        ContractItem("gaps_listed", PROPOSAL, gaps_listed, requires=("proposal_present",)),
        ContractItem("notes_valid", NOTES, notes_valid),
    ]


class PiHarness:
    def __init__(
        self,
        host: ConsultationHost,
        facts: PiFacts,
        reviewer_host: Any | None = None,
    ):
        self.facts = facts
        self.host = host
        #: The host the reviewer's model calls run on; without one no review happens.
        self.reviewer_host = reviewer_host
        self.items = items(facts)
        self.journal = Journal.open(host)
        self.ws = Workspace(host, self.journal)
        self._blocked: str | None = None
        self.pipeline = ActionPipeline(
            host,
            self.ws,
            POLICY,
            ENGINE_KEY,
            [self._guard],
            self._recheck,
            journal=self.journal,
        )

    # -- state ----------------------------------------------------------------------------

    def notes(self) -> list[NoteDraft]:
        return [NoteDraft.model_validate(n) for n in self.ws.get(NOTES) or []]

    def proposal(self) -> NextStepProposal | None:
        value = _proposal_of(self.ws.get(PROPOSAL))
        try:
            return NextStepProposal.model_validate(value) if value else None
        except ValidationError:
            return None

    def entries(self) -> list[DecisionEntry]:
        return self.pipeline.entries()

    def red(self) -> list[str]:
        """The reasons of the items that are not met, as messages for the agent."""
        self._recheck()
        return [
            f"{status.key}: {status.reason}"
            for status in self.journal.state.status.values()
            if status.state is ItemState.red
        ]

    def level(self, action: ActionType) -> Level:
        return effective_level(action, POLICY, ENGINE_KEY)

    def _recheck(self) -> None:
        self.journal.state.status = evaluate(self.items, self.ws, self.journal.state.status)
        self.journal.save()

    # -- guards ---------------------------------------------------------------------------

    def _guard(self, action: ActionType, args: dict[str, Any]) -> str | None:
        if action is PROPOSE:
            return self._blocked or proposal_refusal(
                self.facts,
                args.get("claim_keys") or [],
                NextStepKind(args["next_step"]),
                str(args.get("reason") or ""),
            )
        if action is WRITE_NOTE:
            problem = note_problem(args.get("kind"), str(args.get("text") or ""), self.facts)
            if problem:
                return problem
            if len(self.ws.get(NOTES) or []) >= MAX_NOTES:
                return note_limit_message()
        if action is RANK:
            return ranking_refusal(self.facts.next_research, args.get("ranking"))
        if action is DECIDE:
            return "; ".join(self.red()) or None
        return None

    # -- actions --------------------------------------------------------------------------

    async def _submit(
        self, action: ActionType, args: dict[str, Any], run: Callable[[], Awaitable[Any]]
    ) -> str | None:
        """Run an action through the pipeline. The refusal reason, or None when it ran."""
        outcome = await self.pipeline.submit(action, args, Actor.pi, run)
        if outcome is Outcome.refused:
            return self.pipeline.entries()[-1].reason or "refused"
        return None

    async def read(self, view: str, args: dict[str, Any]) -> None:
        """Log a read-only view call as an action."""

        async def run() -> None:
            return None

        await self._submit(READ_VIEWS, {"view": view, **args}, run)

    async def write_note(self, kind: str, text: str) -> str | None:
        async def run() -> None:
            notes = [*(self.ws.get(NOTES) or []), {"kind": kind, "text": text}]
            self.ws.put(NOTES, notes, Actor.pi)

        return await self._submit(WRITE_NOTE, {"kind": kind, "text": text}, run)

    async def propose(
        self, claim_keys: list[str], step: NextStepKind, reason: str, known_risks: list[str]
    ) -> tuple[str | None, list[str]]:
        """(the refusal or None, the reviewer's remarks). The independent reviewer reads the
        proposal only when the facts allow it, so a refusal by code costs no model call."""
        keys = list(dict.fromkeys(claim_keys))
        args = {
            "claim_keys": keys,
            "next_step": step.value,
            "reason": reason,
            "known_risks": known_risks,
        }
        remarks: list[str] = []
        self._blocked = None
        if proposal_refusal(self.facts, keys, step, reason) is None:
            self._blocked, remarks = await self._review(args)

        async def run() -> None:
            self.ws.put(PROPOSAL, {"question": self.facts.question, **args}, Actor.pi)

        refusal = await self._submit(PROPOSE, args, run)
        self._blocked = None
        return refusal, remarks

    async def rank(self, ranking: Any) -> str | None:
        """Record the PI's order of the next research list, or the refusal: it may reorder the
        list and give each item one reason line, never add or remove one."""
        items = (
            [
                {
                    "proposal_id": str(i.get("proposal_id") or ""),
                    "reason": str(i.get("reason") or ""),
                }
                if isinstance(i, dict)
                else i
                for i in ranking
            ]
            if isinstance(ranking, list)
            else ranking
        )

        async def run() -> None:
            self.ws.put(RANKING, items, Actor.pi)

        return await self._submit(RANK, {"ranking": items}, run)

    def ranking(self) -> list[dict[str, str]] | None:
        """The recorded order, each ``{proposal_id, reason}``; None before a ranking passed."""
        value = self.ws.get(RANKING)
        return value if isinstance(value, list) else None

    async def check_decision(self, text: str) -> str | None:
        """The refusal of a decision by the contract items, recorded in the decision log."""

        async def run() -> None:
            return None

        return await self._submit(DECIDE, {"decision": _digest(text)}, run)

    # -- the independent reviewer ---------------------------------------------------------

    def _candidate(self, args: dict[str, Any]) -> dict[str, Any]:
        f = self.facts
        return {
            "question": f.question,
            **args,
            "computed": {
                "next_step": f.computed_step.value if f.computed_step else None,
                "supported_claims": sorted(f.supported),
                "independent_snapshot": f.independent_snapshot,
                "open_blocking_gaps": list(f.blocking_gaps),
            },
        }

    async def _review(self, args: dict[str, Any]) -> tuple[str | None, list[str]]:
        """(a blocking finding as a refusal, the other findings as remarks)."""
        if self.reviewer_host is None:
            return None, []
        with span(self.host, "review", "proposal") as timer:
            blocked, remarks = await self._reviewed(args)
            timer.result = "rejected" if blocked else "accepted"
        return blocked, remarks

    async def _reviewed(self, args: dict[str, Any]) -> tuple[str | None, list[str]]:
        candidate = self._candidate(args)
        reviewer = object_guard(
            "Proposal reviewer",
            REVIEW_TAXONOMY,
            REVIEW_DUTY,
            lambda _ws: candidate,
            object_name="proposal",
            max_chars=6_000,
        )
        blocking: list[str] = []
        remarks: list[str] = []
        host: Any = self.reviewer_host  # the reviewer's call needs the agent host, not a stage
        with bound_workspace(self.ws):
            for finding in await reviewer.review(host, None):
                verdict = await reviewer.verify(host, finding)
                line = f"{finding.anchor}: {finding.failure_scenario} (fix: {finding.fix})"
                if finding.severity.value == "blocking" and verdict is Verification.confirmed:
                    blocking.append(line)
                else:
                    remarks.append(f"[{finding.severity.value}] {line}"[:300])
        if blocking:
            return "the independent reviewer found a blocking problem: " + " | ".join(
                blocking
            ), remarks
        return None, remarks
