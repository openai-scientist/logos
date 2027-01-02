"""A family read together: every result of its designs, each with its level, its conclusion and
the results it was adjusted with.

The family is read only when every primary design has a frozen result for each part it runs, so
the adjustment sees all the tests at once and no conclusion depends on the order the runs
finished in; a primary hypothesis with no result to use still counts in it. Results that may be
claimed at confirmation are adjusted as the family locked
(Holm across the family, or each design on its own for ``all`` and ``separate``); the leads of
the development rows and of explorations are adjusted within their design, at the full level
(Bender & Lange 2001). A result that is not usable is listed with why, and given no conclusion."""

from __future__ import annotations

from collections import Counter
from typing import Any

from logos_design.check import ahead
from logos_design.model import MODEL_COMPARISONS, Protocol
from logos_design.standard import exact, number, standard_of
from pydantic import BaseModel, ConfigDict

from logos_execution.decide import (
    COMPARISON,
    OPEN,
    Adjustment,
    Claimed,
    Decision,
    answer_of,
    decide,
)
from logos_execution.evidence import fewest_apart, fewest_units
from logos_execution.label import Deviation, Label
from logos_execution.results import Item, Result, Skill
from logos_execution.sensitivity import Sensitivity, retrodesign, spread_of
from logos_execution.words import SAID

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
    #: what the run counted of its rows (``measured.describe``)
    rows: dict[str, Any] | None = None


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
    #: whether neither model of the comparison is shown to beat a constant prediction on these
    #: rows (``no_skill``): the difference is then no finding about which predicts better
    no_skill: bool = False
    #: how many independent units (or rows, when each row is one) the sealed rows were scored on
    units: int | None = None
    #: read by nothing here: ``answer.otherwise`` says which locked analyses answer otherwise. It
    #: stays for the readings frozen with it
    fragile: list[str] = []
    #: what bears on this one result and is read with it
    notes: list[str] = []
    #: how far the blank outcomes would have to lie from the known ones to change the conclusion
    if_blanks_differ: list[str] = []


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
    if "units_a" in (item.units or {}):
        return few_groups(item.units, alpha)
    if item.evidence.method in ("paired_bootstrap", "registered_interval"):
        # the rows, where each is a unit of its own
        return few_units((item.units or {}).get("units", item.evidence.n), alpha)
    return None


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


def over_origins(protocol: Protocol, item: Item) -> bool:
    """Whether the item's interval is a corrected resampled t over origins in time order."""
    return (
        item.evidence.method == "corrected_resampled_t"
        and protocol.validation.scheme.startswith("rolling_origin")
        and len(item.evidence.values) > 1
    )


def _gain(s: Skill) -> str:
    """One model against the constant prediction, in a clause."""
    over = (
        f"better in {s.better} of {s.folds} folds, a gain of {s.gain:.4f} "
        f"[{s.low:.4f}, {s.high:.4f}]"
        if s.low is not None and s.high is not None
        else f"a gain of {s.gain:.4f}"
    )
    return f"{s.name} scores {s.value:.4f} ({over})"


def no_skill(result: Result) -> dict[str, str]:
    """By result key: neither model of the comparison is shown to beat the constant prediction
    the platform scores on the same rows (``Result.skill``), so the difference between them says
    which fails less, not which predicts better. A comparison with the plan's own constant
    baseline has no entry: it is the check itself."""
    by = {s.config: s for s in result.skill}
    out = {}
    for item in result.items:
        pair = [by.get(item.compared or ""), by.get(item.reference or "")]
        if any(s is None or s.shown for s in pair):
            continue
        a, b = pair
        out[item.key] = (
            f"Neither model is shown to beat a constant prediction on the {result.part} rows: in "
            f"{a.metric}, where the constant prediction (the mean of the outcome of the training "
            f"rows) scores {a.floor:.4f}, {_gain(a)} and {_gain(b)}. A gain is counted so that "
            "above zero is better than the constant. A difference between two models that do "
            "not predict says which fails less, not which predicts better: find out why they do "
            "not predict before the difference is read."
        )
    return out


def before_seal(protocol: Protocol, development: Result, units: int | None) -> list[str]:
    """What the development rows already say the sealed rows cannot show: read before they are
    opened, as they open once."""
    if protocol.question_type not in MODEL_COMPARISONS:
        return list(dict.fromkeys(no_skill(development).values()))
    few = few_units(units, _alpha(protocol)) if units is not None else None
    return [
        *([few] if few else []),
        *no_room(protocol, development).values(),
        *dict.fromkeys(no_skill(development).values()),
    ]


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
    return (item.units or {}).get("units")


def after_reading(readings: list[Reading], deviations: list[Deviation]) -> list[Reading]:
    """The readings as they may be claimed now: a deviation that changed a design's test after a
    result was seen leaves the numbers as they were read and lowers the claim to an exploration."""
    late = Counter(d.design for d in deviations if d.changes_test and d.after_results)
    return [
        lowered(
            r,
            f"{late[r.design]} deviation(s) changed a test after a result was seen: the numbers "
            "are as they were read, the claim is an exploration.",
        ) if late[r.design] else r
        for r in readings
    ]  # fmt: skip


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
    return retrodesign(rule.sesoi, se, alpha, item.evidence.df)


def if_blanks_differ(
    protocol: Protocol, item: Item, decision: Decision, rows: dict[str, Any] | None
) -> list[str]:
    """What the blank outcomes would have to average before the locked rule, or the answer to the
    hypothesis, comes out otherwise: the estimate is moved, each end of its range to each line the
    rule reads, until it does. Where both groups hold blanks, both move at once, away from their
    known ones. The spread the blank ones would add is not known: the text says it is left out.
    Nothing for a result that is open already."""
    rule, e = protocol.analysis.rule, item.evidence
    blank = (rows or {}).get("blank_outcomes") or []
    groups = protocol.decisions.groups
    if not blank or groups is None or rule.template not in COMPARISON or not e.tested:
        return []
    # read with others, it is moved on the range wide enough for all of them
    alpha = decision.alpha / (len(decision.read_with) + 1)

    def found(by: float) -> tuple[str | None, str]:
        moved = e.model_copy(update={
            "estimate": e.estimate + by, "draws": [d + by for d in e.draws],
            "centre": None if e.centre is None else e.centre + by,
        })  # fmt: skip
        one = Claimed(key="", design="", member="", rule=rule, evidence=moved)
        (d,) = decide([one], within={}, family=None, level="exploration", alpha=alpha)
        return d.conclusion, answer_of(d, protocol)

    now = found(0.0)
    if now != (decision.conclusion, answer_of(decision, protocol)) or (
        now[0] in OPEN and now[1] in ("inconclusive", "not_answerable")
    ):
        return []
    size, share = rule.sesoi or 0.0, protocol.data.outcome_kind == "binary"
    moves = sorted((line - end for line in {-size, 0.0, size} for end in e.interval(1 - alpha)),
                   key=abs)  # fmt: skip
    what, ways = "share with the outcome" if share else "average", []
    for way in (1, -1):
        move = next((abs(m) for m in moves if m * way > 0 and found(m * 1.001) != now), None)
        # how far each group's blanks can pull the difference this way: a share stops at 0 and 1
        sides = [way if g["group"] == groups.a_label else -way for g in blank]
        room = [(1 - g["mean"] if x > 0 else g["mean"]) if share else 1.0
                for g, x in zip(blank, sides, strict=True)]  # fmt: skip
        pull = sum(g["blank"] / (g["blank"] + g["known"]) * r
                   for g, r in zip(blank, room, strict=True))  # fmt: skip
        if move is None or (share and pull < move):
            continue
        said = found(move * way * 1.001)[1]
        then = f"the answer would then be: {SAID[said]}" if said != now[1] else (
            f"the answer would still be: {SAID[said]}, for another reason")  # fmt: skip
        needs = [g["mean"] + x * r * move / pull
                 for g, x, r in zip(blank, sides, room, strict=True)]  # fmt: skip
        ways.append(" and ".join(
            f"{'above' if x > 0 else 'below'} about "
            + (f"{number(100 * n)}%" if share else number(n))
            + (f" in {g['group']}" if blank[1:] else "")
            for g, x, n in zip(blank, sides, needs, strict=True)
        ) + f" ({then})")  # fmt: skip
    held = " and ".join(f"{g['blank']:,} rows of {g['group']}" for g in blank) + " have no outcome"
    if blank[0].get("most"):
        g = max(blank, key=lambda g: g["blank"])
        held = f"{g['blank']:,} rows have no outcome, most of them of {g['group']}"
    out = f"{held}. "
    if ways:
        only = "" if blank[1:] else " only"
        out += f"The conclusion would change{only} if their {what} were {', or '.join(ways)}"
    else:
        out += "No value they could have would change the conclusion"
    out += (". This keeps the range as wide as it is now; blank ones far from the known ones "
            "would widen it.")  # fmt: skip
    for g in blank:
        out += f" The {what} of the {g['known']:,} known ones"
        out += f" of {g['group']} is " if blank[1:] else " is "
        out += f"{number(100 * g['mean'])}%" if share else number(g["mean"])
        if "low" in g:
            out += f"; 90 in 100 single rows lie from {number(g['low'])} to {number(g['high'])}"
        out += "."
    return [out]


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
    flat_keys: set[str] = set()
    few: dict[str, str | None] = {}
    notes: dict[str, list[str]] = {}
    for m in members:
        primary, tested = _primary(m.protocol, m.result.member)
        # a hypothesis is decided by the comparisons against its design's baseline; a pair the
        # plan reports beside them (the same contrast in another model, against that model's
        # reference) is adjusted within the design, never counted in the family's confirmatory
        # set (I05 adjusted six comparisons for two hypotheses)
        baseline = {c.id for c in m.protocol.matrix if c.role == "baseline"}
        room = no_room(m.protocol, m.result)
        flat = no_skill(m.result)
        flat_keys |= {f"{m.design}/{m.result.part}/{k}" for k in flat}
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
            few[key] = few_for(item, alpha)
            notes[key] = [x[item.key] for x in (flat, room) if item.key in x]
            if over_origins(m.protocol, item):
                notes[key].append(
                    f"The interval is a corrected resampled t over {item.evidence.n} origins in "
                    "time order. The correction was derived for rows resampled at random (Nadeau "
                    "& Bengio 2003); origins in time order are few, each learns from more rows "
                    "than the one before and they cannot be exchanged, so the interval is "
                    "approximate. The difference at each origin, in order: "
                    + ", ".join(f"{v:.4f}" for v in item.evidence.values)
                    + "."
                )
                if (planned := m.protocol.validation.origins or 0) > (item.evidence.n or 0):
                    notes[key].append(
                        f"{item.evidence.n} of the {planned} planned origins ran: rows of one time "
                        "stay on one side, and the data hold too few different times for more."
                    )
            if "units" in (item.units or {}):
                notes[key].append(
                    f"The rows repeat their units: {item.units['units']} independent units are "
                    "behind this estimate, and its interval is computed over them."
                )
            notes[key] += item.counted
            by, steps = m.protocol.validation.group_by, ahead(m.protocol)
            if item.evidence.method == "paired_bootstrap" and (by or steps > 1):
                each = f"the rows that share {', '.join(by)}" if by else (
                    f"{steps} rows in a row, as forecasts {steps} steps ahead share their errors"
                )  # fmt: skip
                notes[key].append(
                    f"The interval draws whole units, not rows: {item.evidence.n} units, each "
                    f"{each}."
                )
            rule = m.protocol.analysis.rule
            if rule.template in COMPARISON and not item.evidence.tested:
                each = "; ".join(exact(v) for v in item.evidence.values)
                readings.append(
                    Reading(
                        design=m.design, member=m.result.member, part=m.result.part, key=key,
                        item=item.label, level=m.label.level, reasons=m.label.reasons,
                        decision=None, notes=notes[key],
                        why_no_conclusion="The difference in each period, in order: "
                        f"{each}; too few periods to test.",
                    )
                )  # fmt: skip
                continue
            by_level[m.label.level].append(
                Claimed(
                    key=key, design=f"{m.design}/{m.result.part}", member=m.result.member,
                    rule=rule, evidence=item.evidence,
                    # a design that names no baseline decides by all its comparisons, as before
                    primary=primary
                    and (not baseline or item.compared is None
                         or bool({item.compared, item.reference} & baseline)),
                    tested=tested,
                )
            )  # fmt: skip
    within_parts = {f"{m.design}/{m.result.part}": within[m.design] for m in members}
    # the locked family is the denominator: a hypothesis with no usable result is still one of it
    came = by_level["confirmation"]
    parts = {t.design.rpartition("/")[2] for t in came}
    locked = {x.id for m in members if m.protocol.family for x in m.protocol.family.members
              if _primary(m.protocol, x.id)[1]}  # fmt: skip
    absent = [
        k for h in sorted(locked - {t.member for t in came})
        for k in [r.key for r in readings if r.member == h and r.part in parts] or [h]
    ]  # fmt: skip
    for level, tests in by_level.items():
        if not tests:
            continue
        for decision in decide(
            tests, within=within_parts, family=combine, level=level, alpha=alpha, absent=absent
        ):
            m, item = found[decision.key]
            readings.append(
                Reading(
                    design=m.design, member=m.result.member, part=m.result.part,
                    key=decision.key, item=item.label, level=level, reasons=m.label.reasons,
                    decision=decision, notes=notes[decision.key],
                    conditions=m.label.conditions,
                    units=_units(item), loss_only=item.key in room,
                    no_skill=decision.key in flat_keys,
                    sensitivity=_sensitivity(m.protocol, item, alpha) if decision.p else None,
                    if_blanks_differ=if_blanks_differ(m.protocol, item, decision, m.rows),
                )
            )  # fmt: skip
    order = list(found)
    for i, r in enumerate(readings):
        if why := few.get(r.key):
            readings[i] = r = lowered(r, why)
        second = found[r.key][0].second or {}
        if second.get("state") == "mismatch":
            readings[i] = lowered(
                r,
                "A second computation, written apart from the first, gave another answer: "
                f"{second.get('why')}. Nothing is confirmed until the reason is found.",
            )
    return sorted(readings, key=lambda r: order.index(r.key))
