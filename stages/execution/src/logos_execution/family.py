"""A family read together: every result of its designs, each with its level, its conclusion and
the results it was adjusted with.

The family is read only when every primary design has a frozen result for each part it runs, so
the adjustment sees all the tests at once and no conclusion depends on the order the runs
finished in. Results that may be claimed at confirmation are adjusted as the family locked
(Holm across the family, or each design on its own for ``all`` and ``separate``); the leads of
the development rows and of explorations are adjusted within their design, at the full level
(Bender & Lange 2001). A result that is not usable is listed with why, and given no conclusion."""

from __future__ import annotations

from typing import Any

from logos_design import survey
from logos_design.model import MODEL_COMPARISONS, Protocol
from logos_design.standard import standard_of
from pydantic import BaseModel, ConfigDict

from logos_execution.decide import Adjustment, Claimed, Decision, decide
from logos_execution.evidence import fewest_apart, fewest_units
from logos_execution.forks import ForkReading, contradicts, is_check
from logos_execution.label import Label
from logos_execution.results import Item, Result
from logos_execution.sensitivity import Sensitivity, retrodesign, spread_of

ADJUSTMENTS: dict[str, Adjustment] = {
    "holm": "holm",
    "benjamini_hochberg": "benjamini_hochberg",
    "bonferroni": "bonferroni",
}


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Member(_Frozen):
    """One frozen result of one design of the family, with its label."""

    design: str
    protocol: Protocol
    result: Result
    label: Label
    #: what the second computation of the run found (``recount``)
    second: dict[str, Any] | None = None


class Reading(_Frozen):
    design: str
    member: str
    part: str
    key: str
    item: str
    level: str
    reasons: list[str]
    #: what the conclusion takes as given, stated beside it
    conditions: list[str] = []
    decision: Decision | None
    why_no_conclusion: str | None = None
    #: what the design could have seen if the true difference were the margin (type S and M)
    sensitivity: Sensitivity | None = None
    #: whether only a loss of the margin could exist here (``no_room``): what the design could
    #: have seen then says nothing of a gain
    loss_only: bool = False
    #: how many independent units (or rows, when each row is one) the sealed rows were scored on
    units: int | None = None
    #: the locked analyses beside the main one that reach another conclusion: the plan's rule
    #: reports such a result as fragile, with both
    fragile: list[str] = []
    #: what bears on this one result and is read with it
    notes: list[str] = []


def few_groups(units: dict[str, int], alpha: float) -> str | None:
    """Why so few independent units on each side cannot confirm a difference of groups."""
    a, b = units["units_a"], units["units_b"]
    if fewest_apart(a, b) <= alpha:
        return None
    return (
        f"The groups hold {a} and {b} independent units: even with every unit of one above every "
        f"unit of the other, chance alone gives that too often at {alpha:g}. A lead, not a "
        "confirmation."
    )


def few_for(item: Item, alpha: float) -> str | None:
    """Why the units behind this result are too few to confirm it, or None."""
    if item.evidence.method == "paired_bootstrap":
        return few_units(item.evidence.n, alpha)
    if item.units is None:
        return None
    if "units_a" in item.units:
        return few_groups(item.units, alpha)
    return few_units(item.units["units"], alpha)


def few_units(units: int, alpha: float) -> str | None:
    """Why ``units`` independent units cannot confirm a result."""
    least = fewest_units(alpha)
    if units >= least:
        return None
    return (
        f"The rows hold {units} independent units: at least {least} are needed before even "
        f"full agreement between them is rare at {alpha:g}. A lead, not a confirmation; its "
        "interval is likely too narrow."
    )


#: metrics of the standard that no model can score above 1
AT_MOST_ONE = ("average_precision", "roc_auc", "r2")


def no_room(protocol: Protocol, result: Result) -> dict[str, str]:
    """By result key: the reference model scores so near the best possible that a gain of the
    margin cannot exist on these rows, whatever the other model does."""
    margin = protocol.analysis.rule.sesoi
    score = {a.config: a for a in result.arms if a.metric == protocol.analysis.primary_metric}
    out = {}
    for item in result.items:
        arm = score.get(item.reference or "")
        if arm is None or not margin or arm.metric not in AT_MOST_ONE or 1 - arm.value >= margin:
            continue
        out[item.key] = (
            f"No room for a gain: {arm.name} already scores {arm.value:.4f} in {arm.metric} on "
            f"the {result.part} rows, so at most {1 - arm.value:.4f} can be gained, less than the "
            f"margin of {margin:g}. A meaningful gain could not be found here; only a loss could."
        )
    return out


def before_seal(protocol: Protocol, development: Result, units: int | None) -> list[str]:
    """What the development rows already say the sealed rows cannot show: read before they are
    opened, as they open once."""
    if protocol.question_type not in MODEL_COMPARISONS:
        return []
    few = few_units(units, _alpha(protocol)) if units is not None else None
    return [*([few] if few else []), *no_room(protocol, development).values()]


def with_forks(readings: list[Reading], forks: list[ForkReading]) -> list[Reading]:
    """The readings, each one a locked analysis beside it disagrees with marked fragile; where
    half of those that ran or more speak against it, the claim is a lead (``lowered``)."""
    beside: dict[str, list[ForkReading]] = {}
    for f in forks:
        if f.holds is not None and f.decision is not None and is_check(f.fork):
            beside.setdefault(f"{f.design}/{f.part}/{f.key}", []).append(f)
    out = []
    for r in readings:
        ran = beside.get(r.key, [])
        other = [f"{f.name}: {f.decision.text}" for f in ran if f.holds is False and f.decision]
        against = [
            f for f in ran
            if f.decision and r.decision and contradicts(
                f.decision.conclusion, f.decision.interval, f.main, r.decision.estimate)
        ]  # fmt: skip
        r = r.model_copy(update={"fragile": other})
        if against and 2 * len(against) >= len(ran):
            r = lowered(
                r,
                f"{len(against)} of the {len(ran)} analyses planned beside it contradict it "
                f"({', '.join(f.name for f in against[:3])}): a lead, until the reason is found.",
            )
        out.append(r)
    return out


def lowered(reading: Reading, why: str) -> Reading:
    """The reading with its claim brought down to an exploration. Only ever after the family was
    read: a result taken out of the confirmations before would shrink the family the others are
    adjusted in, and so change what they conclude."""
    if reading.level != "confirmation":
        return reading
    return reading.model_copy(update={"level": "exploration", "reasons": [why]})


def _units(item: Item) -> int | None:
    if item.evidence.method == "paired_bootstrap":
        return item.evidence.n
    return item.units["units"] if item.units else None


def after_reading(readings: list[Reading], changed: dict[str, int]) -> list[Reading]:
    """The readings as they may be claimed now: a deviation that changed a design's test after
    its results were read (``changed``: how many, by design) leaves the numbers as they were read
    and lowers the claim to an exploration."""
    out = []
    for r in readings:
        n = changed.get(r.design, 0)
        if n:
            r = lowered(
                r,
                f"{n} deviation(s) changed a test after the results were read: the numbers are "
                "as they were read, the claim is now an exploration.",
            )
        out.append(r)
    return out


def _sensitivity(protocol: Protocol, item: Item, alpha: float) -> Sensitivity | None:
    """Type S and M of a difference read against a margin; none for anything else."""
    rule = protocol.analysis.rule
    if rule.template != "comparison_min_effect_equivalence" or not rule.sesoi:
        return None
    if few_for(item, alpha) is not None:
        return None  # the spread of so few units is itself too uncertain to read a power from
    se = spread_of(item.evidence)
    if not se:
        return None
    return retrodesign(rule.sesoi, se, alpha)


def _alpha(protocol: Protocol) -> float:
    """The level the plan was locked with, never the standard's or the configuration's now."""
    return standard_of(protocol).alpha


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
    why: dict[str, list[str]] = {}
    notes: dict[str, list[str]] = {}
    for m in members:
        primary, tested = _primary(m.protocol, m.result.member)
        room = no_room(m.protocol, m.result)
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
            few = None
            if m.label.level == "confirmation":
                few = few_for(item, alpha) or survey.not_done(m.protocol, item.method)
            level = "exploration" if few else m.label.level
            why[key] = [few] if few else m.label.reasons
            notes[key] = [room[item.key]] if item.key in room else []
            if item.units is not None:
                notes[key].append(
                    f"The rows repeat their units: {item.units['units']} independent units are "
                    "behind this estimate, and its interval is computed over them."
                )
            notes[key] += item.counted
            by = m.protocol.validation.group_by
            if item.evidence.method == "paired_bootstrap" and by:
                notes[key].append(
                    f"The interval draws whole units, not rows: {item.evidence.n} units, each "
                    f"the rows that share {', '.join(by)}."
                )
            by_level[level].append(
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
                    key=decision.key, item=item.label, level=level, reasons=why[decision.key],
                    decision=decision, notes=notes[decision.key],
                    conditions=m.label.conditions,
                    units=_units(item), loss_only=item.key in room,
                    sensitivity=_sensitivity(m.protocol, item, alpha) if decision.p else None,
                )
            )  # fmt: skip
    order = list(found)
    for i, r in enumerate(readings):
        second = found[r.key][0].second or {}
        if second.get("state") == "mismatch":
            readings[i] = lowered(
                r,
                "A second computation, written apart from the first, gave another answer: "
                f"{second.get('why')}. Nothing is confirmed until the reason is found.",
            )
    return sorted(readings, key=lambda r: order.index(r.key))
