"""The findings of the bundle as the report renders them: one per hypothesis, written by the
execution stage, with the researcher's selection of a locked answer marked when one is stored.
Nothing here words the answer: ``logos_contract.handoff_finding`` holds the one wording."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from logos_contract.artifacts import SettledPremise
from logos_contract.handoff_decisions import ANSWER_SELECTED, COLUMN_TIME, Decision
from logos_contract.handoff_finding import ResearchFinding, order_words, with_selection

from management.research.package.common import (
    BUNDLE,
    as_dict,
    as_list,
    get,
    plain,
    plan_hypotheses,
    with_unit,
)

#: Said in place of the first screen when the bundle holds no finding.
NO_FINDING = (
    "The bundle of this run holds no finding: it was published before findings existed, or the "
    "run ended before the unseal."
)


MARK = re.compile(r"\{\{([A-Za-z0-9_.:-]+)\}\}")
#: The parts of a model reading, in the order a reader takes them, with their labels.
_PARTS = (
    ("size", "Size"),
    ("against_known", "Against what was known"),
    ("would_change", "What would change it"),
)


#: Who can settle an assumption of a reading, by who made it: what nobody stated, or the agent
#: chose, is the researcher's to state or confirm; what code chose is settled by a next study.
_SETTLED_BY = {"researcher": "researcher", "agent": "researcher", "no_one": "researcher"}


def _filler(bundle: Mapping[str, Any]) -> Callable[[Any], str]:
    """Fills each ``{{mark}}`` of a reading from the computed facts the reading was given."""
    held = {
        str(f.get("key")): f
        for f in as_list(as_dict(bundle.get("interpretation")).get("facts"))
        if isinstance(f, dict)
    }

    def value(found: re.Match[str]) -> str:
        fact = held.get(found.group(1))
        if fact is None or fact.get("value") is None:
            return "[value not recorded]"
        return with_unit(fact["value"], fact.get("unit"))

    return lambda text: MARK.sub(value, str(text or ""))


def settling_questions(finding: ResearchFinding, bundle: Mapping[str, Any]) -> list[dict[str, str]]:
    """What the model's reading says would settle each assumption it rests on, with the owner
    that follows from who made the assumption."""
    fill = _filler(bundle)
    return [
        {
            "text": f"{finding.hypothesis_id}: {fill(item['settles'])}",
            "owner": _SETTLED_BY.get(str(item.get("made_by")), "next study"),
        }
        for item in as_list((finding.reading or {}).get("rests_on"))
        if isinstance(item, dict) and item.get("settles")
    ]


def reading_lines(reading: Mapping[str, Any], bundle: Mapping[str, Any]) -> list[str]:
    """The model's reading of one result, one line per part, with each ``{{mark}}`` filled from
    the computed facts the reading was given. The model's own claims about who made an
    assumption are not repeated: the premises of the finding say who did, from the records."""
    fill = _filler(bundle)
    lines = [
        f"It rests on: {fill(a.get('assumption'))} What would settle it: {fill(a.get('settles'))}"
        for a in as_list(reading.get("rests_on"))
        if isinstance(a, dict)
    ]
    lines += [
        f"Explanation ({plain(e.get('kind'))}): {fill(e.get('statement'))} For it: "
        f"{fill(e.get('support'))} Against it: {fill(e.get('against'))} What tells it apart: "
        f"{fill(e.get('test'))}"
        for e in as_list(reading.get("explanations"))
        if isinstance(e, dict)
    ]
    for key, label in _PARTS:
        if text := as_dict(reading.get(key)).get("text"):
            lines.append(f"{label}: {fill(text)}")
    left = [f"{plain(k)} ({fill(v)})" for k, v in as_dict(reading.get("left_out")).items()]
    if left:
        lines.append("Left out by the model, with its reason: " + "; ".join(left) + ".")
    return lines


def selections(answers: Sequence[Mapping[str, Any]]) -> dict[str, Decision]:
    """The researcher's newest selection among the run's stored answers, by hypothesis: a later
    selection supersedes an earlier one."""
    found: dict[str, Decision] = {}
    for answer in answers:
        raw = answer.get("selection")
        if isinstance(raw, dict) and raw.get("kind") == ANSWER_SELECTED:
            decision = Decision.model_validate(raw)
            found[decision.subject] = decision
    return found


def hypothesis_exposure(objects: Mapping[str, Any], hypothesis_id: str) -> list[str]:
    """The exposure columns of a hypothesis of the run's plan, sorted; empty when not held."""
    for hypothesis in plan_hypotheses(objects):
        if hypothesis.get("id") == hypothesis_id:
            program = hypothesis.get("program") or {}
            exposure = program.get("exposure") or hypothesis.get("exposure") or []
            return sorted({e for e in exposure if isinstance(e, str)})
    return []


def asked_columns(finding: ResearchFinding) -> list[str]:
    """The columns whose order the finding asks: one question each, or its decisive question."""
    decisive = finding.decisive.columns if finding.decisive else []
    return [q.column for q in finding.questions] or list(decisive)


def selects_under(finding: ResearchFinding, order: Mapping[str, str]) -> tuple[str | None, str]:
    """The locked program the order of every asked column (``before`` or ``after``) selects,
    and, when none does, what would compute it."""
    if not finding.combinations and len(set(order.values())) == 1:
        # a finding written before the questions: one word for every column is its one reply
        word = next(iter(order.values()))
        asked = finding.decisive.replies if finding.decisive else []
        reply = next((r for r in asked if r.reply == word), None)
        return (reply.selects if reply else None), "no answer was locked for this reply"
    found = next((c for c in finding.combinations if c.order == dict(order)), None)
    if found is None or found.selects is None:
        return None, found.missing if found is not None else "no answer was locked for this order"
    return found.selects, ""


#: What a selection made from premises says of where the order was stated.
SETTLED_FROM = "it selects one of the answers locked before the unseal and computes nothing"


def _settled(finding: ResearchFinding, orders: Mapping[str, SettledPremise]) -> Decision | None:
    """The selection the premises in force make for ``finding``: when the researcher settled the
    order of every column it asks (before or after), the locked answer that order selects, with
    the run and the day each order was settled in. None when one order is open or no locked
    answer holds under them."""
    columns = asked_columns(finding)
    held = [orders.get(c) for c in columns]
    if finding.decisive is None or not columns or any(p is None for p in held):
        return None
    premises = [p for p in held if p is not None]
    order = {c: str(p.record.value) for c, p in zip(columns, premises, strict=True)}
    selects, _missing = selects_under(finding, order)
    if selects is None:
        return None
    where = "; ".join(
        f"{c} settled in run {p.run_id[:8]} on {p.settled_at[:10]}"
        for c, p in zip(columns, premises, strict=True)
    )
    newest = max(premises, key=lambda p: p.settled_at)
    return Decision(
        id=f"{ANSWER_SELECTED}:{finding.hypothesis_id}@{newest.record_id}",
        kind=ANSWER_SELECTED,
        subject=finding.hypothesis_id,
        value={
            "experiment_id": selects,
            "columns": finding.decisive.columns,
            "order": order if finding.combinations else next(iter(order.values())),
        },
        by="researcher",
        reason=f"{order_words(order)}. The researcher stated the order: {where}; {SETTLED_FROM}.",
        evidence_refs=[r for p in premises for r in p.record.evidence_refs[:1]],
        answer_ref=newest.record_id,
        status="confirmed",
        stage="platform",
        at=newest.settled_at,
    )


def findings_of(
    objects: Mapping[str, Any],
    answers: Sequence[Mapping[str, Any]] = (),
    premises: Sequence[SettledPremise] = (),
) -> dict[str, ResearchFinding]:
    """The bundle's findings by hypothesis, each with the selection in force applied: the one the
    order the researcher settled on the file (``premises``, from any run of theirs) selects,
    else the run's own newest selection. The manifest, the report and the selection route all
    read the findings here. Nothing is computed: a selection marks an answer locked before the
    unseal, and a bundle written before the unseal holds no finding."""
    chosen = selections(answers)
    found: dict[str, ResearchFinding] = {}
    for raw in as_list(get(objects, BUNDLE).get("findings")):
        finding = ResearchFinding.model_validate(raw)
        own = chosen.get(finding.hypothesis_id)
        # an order holds only for the exposure it was settled against
        exposure = hypothesis_exposure(objects, finding.hypothesis_id)
        orders = {
            p.record.subject: p
            for p in premises
            if p.record.kind == COLUMN_TIME
            and p.record.value in ("before", "after")
            and exposure
            and sorted(p.exposure) == exposure
        }
        settled = _settled(finding, orders)
        if settled is not None and (
            own is None or (own.value or {}).get("experiment_id") != settled.value["experiment_id"]
        ):
            finding = with_selection(finding, settled)
        elif own is not None:
            finding = with_selection(finding, own)
        found[finding.hypothesis_id] = finding
    return found
