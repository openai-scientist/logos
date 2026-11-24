"""Next research: the list of proposed next questions code builds at a run close.

Each proposal is one plain sentence from a fact the run computed: the next step of each main
verdict of the evidence bundle, each exploration candidate with its confirmation tier, and each
signal the run left unresolved. Freshness is code's: a `replicate` step, or a claim that earlier
runs on the same dataset file already unsealed, becomes a proposal that asks for new data, never a
test on the same rows. A candidate was found on rows this run has spent, so it too asks for new
data. The PI may rank the list; the researcher picks. No verdict word, grade or number is in a
proposal: a later run on the same rows must not read a result from it."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from logos_contract import ResearchProposal
from logos_contract.artifacts import Signal
from logos_contract.handoff import ConfirmationTier, EvidenceBundle, NextStepKind

#: A signal's own words are cut at this length.
_DETAIL_CHARS = 200

_NEW_DATA = "Test the claim {key} again on new data: {why}."
_REPLICATE_WHY = "only a test on an independent data file can settle it"
_NOT_FRESH_WHY = (
    "earlier runs on this dataset file already saw its result, so a test on the same rows would "
    "not be independent"
)
_STEP_TEXT = {
    NextStepKind.write_paper: "Write up the claim {key}: the locked plan names the paper as its "
    "next step.",
    NextStepKind.collect_more_data: "Collect more data for the claim {key}: the locked plan names "
    "more data as its next step.",
    NextStepKind.explore_signal: "Explore the signal behind the claim {key} in a new "
    "pre-registered study: the locked plan names this as its next step.",
    NextStepKind.revise_plan: "Revise the plan for the claim {key}: the locked plan names a "
    "revised plan as its next step.",
    NextStepKind.confirm_order: "State when the columns the claim {key} turns on were recorded: "
    "each answer was locked before the results were opened, and the order selects one.",
}
_TIER_WORDS = {
    ConfirmationTier.replicated: "it held on a second data file as well",
    ConfirmationTier.reserve: "it held on rows kept back from the start",
    ConfirmationTier.unsealed_untouched: "it was checked only on rows already opened",
    ConfirmationTier.unsealed_touched: "it was checked only on rows already opened",
}


@dataclass(frozen=True)
class Proposal:
    source: str
    text: str
    claim_key: str | None = None


def _main_verdicts(bundle: EvidenceBundle) -> list[dict[str, Any]]:
    """The verdicts of the main programs: those whose result is a confirmatory result."""
    mains = {r.get("experiment_id") for r in bundle.confirmatory_results}
    return [v for v in bundle.verdicts if v.get("experiment_id") in mains]


def _step(raw: Any) -> NextStepKind | None:
    try:
        return NextStepKind(raw)
    except ValueError:
        return None


def _verdict_proposal(verdict: dict[str, Any]) -> Proposal | None:
    key = verdict.get("claim_key")
    step = _step(verdict.get("next_step"))
    if not isinstance(key, str) or not key or step is None:
        return None
    if (verdict.get("not_fresh") or {}).get("earlier_runs"):
        text = _NEW_DATA.format(key=key, why=_NOT_FRESH_WHY)
    elif step is NextStepKind.replicate:
        text = _NEW_DATA.format(key=key, why=_REPLICATE_WHY)
    else:
        text = _STEP_TEXT[step].format(key=key)
    return Proposal(f"claim {key}", text, key)


def _candidate_proposal(candidate) -> Proposal:
    card = candidate.details.get("card") or {}
    name = str(card.get("id") or candidate.claim_key)
    where = f"{card['modifier']} = {card['level']}" if card.get("modifier") else candidate.claim_key
    text = (
        f"Test the exploration candidate {name} ({where}) as a pre-registered hypothesis on new "
        f"data: {_TIER_WORDS[candidate.confirmation_tier]}, and this run has spent its rows."
    )
    return Proposal(f"candidate {name}", text, candidate.claim_key)


def _signal_proposal(signal: Signal) -> Proposal:
    detail = (signal.detail or "").strip()
    if len(detail) > _DETAIL_CHARS:
        detail = detail[: _DETAIL_CHARS - 3].rsplit(" ", 1)[0] + "..."
    text = f"Resolve the {signal.kind.value} signal of the {signal.stage} stage in a new run" + (
        f": {detail}" if detail else "."
    )
    if not text.endswith((".", "...")):
        text += "."
    return Proposal(f"signal {signal.id}", text)


def build_proposals(bundle: EvidenceBundle | None, signals: Iterable[Signal]) -> list[Proposal]:
    """The proposals of a closed run, in a fixed order: the main verdicts, then the candidates,
    then the signals, each once."""
    found: list[Proposal] = []
    if bundle is not None:
        found += [p for v in _main_verdicts(bundle) if (p := _verdict_proposal(v))]
        found += [_candidate_proposal(c) for c in bundle.candidates]
    found += [_signal_proposal(s) for s in signals]
    seen: set[str] = set()
    return [p for p in found if not (p.source in seen or seen.add(p.source))]


def to_wire(proposals: Sequence[Proposal]) -> list[ResearchProposal]:
    """The list as the PI ranks it; the id is the place in code order."""
    return [
        ResearchProposal(proposal_id=f"P{i}", text=p.text, source=p.source)
        for i, p in enumerate(proposals, start=1)
    ]
