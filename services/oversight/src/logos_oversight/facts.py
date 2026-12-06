"""The computed facts a proposal is checked against, read from the hand-off objects and the
project views, and the rules that turn them into refusals. Nothing here comes from model text."""

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from logos_contract import ConsultationKind, ConsultationRequest
from logos_contract.handoff import (
    AnalysisPlan,
    DatasetSnapshot,
    HypothesisSet,
    LiteratureBase,
    Lock,
    NextStepKind,
)

from logos_oversight.workspace import ArtifactError, Workspace

#: Claim keys listed in a refusal at most, so the observation stays short.
SHOWN_KEYS = 8
#: A reason line of the next research ranking is at most this many characters.
MAX_RANK_REASON = 300
_DIGIT = re.compile(r"\d")


@dataclass(frozen=True)
class PiFacts:
    #: The pinned question of the run (the case's problem); empty before one is chosen.
    question: str = ""
    #: Claim keys of the hypothesis set, the project's claim ledger and the evidence records.
    claim_keys: frozenset[str] = frozenset()
    #: Claim keys with a `supported` verdict in this run's evidence records or the project views,
    #: which hide a verdict made on the run's own snapshot.
    supported: frozenset[str] = frozenset()
    #: A validation source whose file differs from the main snapshot's.
    independent_snapshot: bool = False
    #: The next step the evidence bundle computed.
    computed_step: NextStepKind | None = None
    #: Finding ids of the open blocking findings of the latest review.
    blocking_gaps: tuple[str, ...] = ()
    #: Record ids a note may name.
    record_ids: frozenset[str] = frozenset()
    #: Why a fact is missing, for the briefing.
    gaps: tuple[str, ...] = ()
    #: A proposal is required: a stage outcome with a computed next step and a claim key. Earlier
    #: stages have no result, so no next step of this kind applies to them.
    needs_proposal: bool = False
    #: At the close: the ids of the next research list code built, in code order. The PI ranks
    #: exactly these.
    next_research: tuple[str, ...] = ()
    #: Papers the literature review included, from its flow; None when no review was handed off.
    literature_included: int | None = None
    #: The columns whose order with the exposure the plan leaves unconfirmed, sorted.
    open_orders: tuple[str, ...] = ()
    #: Every column name of the dataset dictionary and the plan, lower case.
    columns: frozenset[str] = frozenset()
    #: The spec hash of the plan lock the researcher made, when the run holds one.
    locked_spec: str | None = None


def _included(literature: LiteratureBase | None) -> int | None:
    value = (literature.prisma_flow if literature else {}).get("included")
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _plan_orders(plan: AnalysisPlan | None) -> tuple[set[str], set[str]]:
    """The columns the plan leaves unconfirmed, and every column the plan names."""
    open_orders: set[str] = set()
    named: set[str] = set()
    if plan is None:
        return open_orders, named
    for entry in plan.robustness.values():
        if isinstance(entry, dict) and isinstance(entry.get("timing_unconfirmed"), list):
            open_orders |= {str(c) for c in entry["timing_unconfirmed"]}
    for h in plan.hypotheses:
        for key in ("exposure", "outcome", "covariates", "variables"):
            if isinstance(h.get(key), list):
                named |= {str(c) for c in h[key]}
    return open_orders, named | open_orders


def _independent(snapshot: DatasetSnapshot | None) -> bool:
    """A source with role `validation` and a file sha256 that differs from the primary's."""
    if snapshot is None:
        return False
    by_role = {str(s.get("role")): str(s.get("sha256") or "") for s in snapshot.sources}
    validation, primary = by_role.get("validation"), by_role.get("primary")
    return bool(validation) and validation != primary


async def load_facts(req: ConsultationRequest, ws: Workspace) -> PiFacts:
    gaps: list[str] = []
    stage = req.situation.stage_key
    views = await ws.project_views()
    hypotheses = await ws.handoff(HypothesisSet)
    snapshot = await ws.handoff(DatasetSnapshot)
    docs, unreadable = await ws.all_evidence_records()
    if unreadable:
        gaps.append(f"{unreadable} evidence records artifacts could not be read")
    keys: set[str] = set()
    record_ids: set[str] = set()
    supported: set[str] = set()
    for doc in docs:
        for record in doc.get("records") or []:
            if isinstance(record, dict):
                if record.get("claim_key"):
                    keys.add(str(record["claim_key"]))
                    if record.get("verdict") == "supported":
                        supported.add(str(record["claim_key"]))
                if record.get("record_id"):
                    record_ids.add(str(record["record_id"]))
    if views is not None:
        keys |= {c.claim_key for c in views.claims}
        supported |= {c.claim_key for c in views.claims if c.status == "supported"}
        record_ids |= {r.record_id for r in views.records}
        gaps += views.gaps
    if hypotheses is not None:
        keys |= {h.claim_key for h in hypotheses.hypotheses}
    try:
        findings = await ws.review_findings(stage)
    except ArtifactError:
        findings = []
        gaps.append("the latest review could not be read")
    blocking = tuple(
        dict.fromkeys(str(f["finding_id"]) for f in findings if f.get("severity") == "blocking")
    )
    computed_step = await ws.next_step()
    literature = await ws.handoff(LiteratureBase)
    open_orders, plan_columns = _plan_orders(await ws.handoff(AnalysisPlan))
    lock = await ws.handoff(Lock)
    dictionary = {
        str(row.get("column") or row.get("name") or "")
        for row in (snapshot.dictionary if snapshot else [])
    }
    return PiFacts(
        literature_included=_included(literature),
        open_orders=tuple(sorted(open_orders)),
        columns=frozenset(c.lower() for c in (dictionary | plan_columns) if c),
        locked_spec=lock.spec_hash if lock else None,
        question=req.case.problem.text if req.case.problem else "",
        claim_keys=frozenset(keys),
        supported=frozenset(supported),
        independent_snapshot=_independent(snapshot),
        computed_step=computed_step,
        blocking_gaps=blocking,
        record_ids=frozenset(record_ids),
        gaps=tuple(gaps),
        needs_proposal=(
            req.kind == ConsultationKind.stage_outcome and computed_step is not None and bool(keys)
        ),
        next_research=tuple(p.proposal_id for p in req.next_research)
        if req.kind == ConsultationKind.close
        else (),
    )


def ranking_refusal(expected: Iterable[str], ranking: Any) -> str | None:
    """Why a ranking of the next research list is refused, as a message that tells the agent what
    to change. The ranking names every proposal of the list once, in the new order, each with one
    reason line: no added and no removed item, no digit in a reason."""
    expected = list(expected)
    if not isinstance(ranking, list) or not all(isinstance(i, dict) for i in ranking):
        return "`ranking` must be a list of objects, each with `proposal_id` and `reason`"
    ids = [str(item.get("proposal_id") or "") for item in ranking]
    if repeated := sorted({i for i in ids if ids.count(i) > 1}):
        return f"proposals {repeated} appear more than once: name each proposal once"
    if added := [i for i in ids if i not in expected]:
        return (
            f"proposals {added} are not on the list code built ({expected}): you may reorder the "
            "list, never add an item"
        )
    if removed := [i for i in expected if i not in ids]:
        return (
            f"proposals {removed} are missing: you may reorder the list, never remove an item; "
            "rank every proposal"
        )
    for pid, item in zip(ids, ranking, strict=True):
        reason = str(item.get("reason") or "").strip()
        if not reason or "\n" in reason:
            return f"give {pid} one reason line, not empty and without a line break"
        if len(reason) > MAX_RANK_REASON:
            return f"the reason of {pid} is over {MAX_RANK_REASON} characters; shorten it"
        if _DIGIT.search(reason):
            return f"the reason of {pid} holds a digit: numbers come from code, so say it in words"
    return None


_LITERATURE_CLAIM = re.compile(
    r"literature[- ](?:informed|based)|supported by (?:the )?literature", re.IGNORECASE
)
_ORDER_SENTENCE = re.compile(r"\b(?:timing|order)\b", re.IGNORECASE)
_UNCONFIRMED = re.compile(
    r"unconfirmed|not (?:been )?confirmed|unverified|unsettled", re.IGNORECASE
)
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+|\n+")


def close_source_refusal(note: str, facts: PiFacts) -> str | None:
    """Why a sentence of the close note says what the records do not hold, as a message that
    tells the agent what to change: a literature claim when no paper was included, and an
    unconfirmed order or timing for a column the plan does not leave open."""
    for sentence in _SENTENCE_END.split(note):
        if facts.literature_included == 0 and _LITERATURE_CLAIM.search(sentence):
            return (
                "the sentence claims literature support, but the literature review included 0 "
                f"papers: {sentence.strip()!r}. Say it without the literature"
            )
        if _ORDER_SENTENCE.search(sentence) and _UNCONFIRMED.search(sentence):
            words = {w.lower() for w in re.findall(r"\w+", sentence)}
            if wrong := sorted((words & facts.columns) - {c.lower() for c in facts.open_orders}):
                return (
                    f"the sentence calls the order of {wrong} unconfirmed, but the plan's open "
                    f"orders are {list(facts.open_orders)}: {sentence.strip()!r}. Name only "
                    "those columns"
                )
    return None


def proposal_refusal(
    facts: PiFacts, claim_keys: Iterable[str], step: NextStepKind, reason: str
) -> str | None:
    """Why a proposal is refused, as a message that tells the agent what to change."""
    keys = list(dict.fromkeys(claim_keys))
    if not keys:
        return "name at least one claim key of the claim ledger in `claim_keys`"
    if unknown := [k for k in keys if k not in facts.claim_keys]:
        known = ", ".join(sorted(facts.claim_keys)[:SHOWN_KEYS])
        return f"unknown claim keys {unknown}; the claims you can name are: {known}"
    # The step the evidence bundle computed is a fact: code already applied its rules to it.
    if step is NextStepKind.replicate and step is not facts.computed_step:
        if unsupported := [k for k in keys if k not in facts.supported]:
            return (
                f"replicate needs a claim with a supported verdict; {unsupported} have none "
                "in the project views"
            )
        if not facts.independent_snapshot:
            return (
                "replicate needs an independent snapshot: a validation source whose file differs "
                "from the main snapshot's, and the dataset snapshot has none"
            )
    if facts.computed_step is not None and step is not facts.computed_step and not reason.strip():
        return (
            f"the evidence bundle computed the next step {facts.computed_step.value}; say why "
            f"you propose {step.value} in `reason`"
        )
    return None


def unlisted_gaps(facts: PiFacts, known_risks: Iterable[str]) -> list[str]:
    """Open blocking findings that no known risk names."""
    text = "\n".join(known_risks)
    return [g for g in facts.blocking_gaps if g not in text]


async def hypothesis_set_line(ws: Workspace) -> str | None:
    """The hypotheses of the hypothesis hand-off, from the object itself: how many, which claims
    and which one is primary. None when the catalogue has no valid hand-off set."""
    found = await ws.handoff(HypothesisSet)
    if found is None:
        return None
    items = [
        f"{h.id or f'H{i}'} {h.claim_key}" + (" (primary)" if h.primary else "")
        for i, h in enumerate(found.hypotheses, start=1)
    ]
    return (
        f"Hypothesis hand-off (hypothesis.set v{found.version}): {len(items)} hypotheses, the "
        "ones the researcher took on to experiment design. Experiment design numbers them in "
        f"this order: {'; '.join(items)}. Count them here, not in the notebook: a note or "
        "handoff line of yours does not change this set."
    )
