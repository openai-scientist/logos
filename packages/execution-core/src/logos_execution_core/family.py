"""A family read together: every result of its designs, each with its level, its conclusion and
the results it was adjusted with.

The family is read only when every primary design has a frozen result for each part it runs, so
the adjustment sees all the tests at once and no conclusion depends on the order the runs
finished in. Results that may be claimed at confirmation are adjusted as the family locked
(Holm across the family, or each design on its own for ``all`` and ``separate``); the leads of
the development rows and of explorations are adjusted within their design, at the full level
(Bender & Lange 2001). A result that is not usable is listed with why, and given no conclusion."""

from __future__ import annotations

from logos_design.model import Protocol
from logos_design.standard import load
from pydantic import BaseModel, ConfigDict

from logos_execution_core.decide import Adjustment, Claimed, Decision, decide
from logos_execution_core.label import Label
from logos_execution_core.results import Item, Result
from logos_execution_core.sensitivity import Sensitivity, retrodesign, spread_of

ADJUSTMENTS: dict[str, Adjustment] = {
    "holm": "holm",
    "benjamini_hochberg": "benjamini_hochberg",
    "bonferroni": "bonferroni",
}


class _M(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Member(_M):
    """One frozen result of one design of the family, with its label."""

    design: str
    protocol: Protocol
    result: Result
    label: Label


class Reading(_M):
    design: str
    member: str
    part: str
    key: str
    item: str
    level: str
    reasons: list[str]
    decision: Decision | None
    why_no_conclusion: str | None = None
    #: what the design could have seen if the true difference were the margin (type S and M)
    sensitivity: Sensitivity | None = None


def _sensitivity(protocol: Protocol, item: Item, alpha: float) -> Sensitivity | None:
    """Type S and M of a difference read against a margin; none for anything else."""
    rule = protocol.analysis.rule
    if rule.template != "comparison_min_effect_equivalence" or not rule.sesoi:
        return None
    se = spread_of(item.evidence)
    if not se:
        return None
    return retrodesign(rule.sesoi, se, alpha)


def _alpha(protocol: Protocol) -> float:
    return float(load(protocol.standard).data.get("diagnosis", {}).get("alpha", 0.05))


def _primary(protocol: Protocol, member: str) -> tuple[bool, bool]:
    fam = protocol.family
    if fam is None:
        return True, True
    me = next((m for m in fam.members if m.id == member), None)
    if me is None:
        return False, False
    return me.primary, me.primary and me.claim != "exploratory"


def read_family(members: list[Member]) -> list[Reading]:
    if not members:
        return []
    combine = next((m.protocol.family.combine for m in members if m.protocol.family), None)
    alpha = _alpha(members[0].protocol)
    within = {m.design: ADJUSTMENTS.get(m.protocol.analysis.multiplicity, "none") for m in members}
    by_level: dict[str, list[Claimed]] = {"confirmation": [], "exploration": []}
    readings: list[Reading] = []
    found: dict[str, tuple[Member, Item]] = {}
    for m in members:
        primary, tested = _primary(m.protocol, m.result.member)
        for item in m.result.items:
            key = f"{m.design}/{m.result.part}/{item.key}"
            found[key] = (m, item)
            if m.label.level == "not_usable":
                readings.append(
                    Reading(
                        design=m.design, member=m.result.member, part=m.result.part, key=key,
                        item=item.label, level="not_usable", reasons=m.label.reasons,
                        decision=None, why_no_conclusion=" ".join(m.label.reasons),
                    )
                )  # fmt: skip
                continue
            # the design part runs within the design, so a development lead is never in the
            # family's confirmation set
            by_level[m.label.level].append(
                Claimed(
                    key=key, design=f"{m.design}/{m.result.part}", member=m.result.member,
                    rule=m.protocol.analysis.rule, evidence=item.evidence,
                    primary=primary, tested=tested,
                )
            )  # fmt: skip
    within_parts = {f"{m.design}/{m.result.part}": within[m.design] for m in members}
    for level, tests in by_level.items():
        if not tests:
            continue
        for decision in decide(
            tests, within=within_parts, family=combine, level=level, alpha=alpha
        ):
            m, item = found[decision.key]
            readings.append(
                Reading(
                    design=m.design, member=m.result.member, part=m.result.part,
                    key=decision.key, item=item.label, level=level, reasons=m.label.reasons,
                    decision=decision,
                    sensitivity=_sensitivity(m.protocol, item, alpha) if decision.p else None,
                )
            )  # fmt: skip
    order = list(found)
    return sorted(readings, key=lambda r: order.index(r.key))
