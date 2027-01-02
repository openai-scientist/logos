"""Whether the locked answer survives the other reasonable ways of cleaning the data.

A table can be cleaned in several defensible ways, and a study reports one. Here the same locked
code has run on the tables the others make, and their numbers are read beside the main one (Steegen
et al. 2016, a multiverse analysis; Simonsohn et al. 2020, a specification curve).

It is a robustness check of a conclusion already fixed: ``compare`` takes the frozen main result
and gives no pooled estimate, no p-value over the ways and no best way. Each way is read by the
plan's own rule with the adjustment the plan makes within the design, beside the main result read
the same way (``forks.same_answer``); the adjustment over the other hypotheses of a family is not
made, for their results on the other tables are not here, and the reader is told
(``across``). The denominator is every way the record leaves open: those whose table is one already
run, those that failed, those that gave this result no number and those past the cap or the time
are each counted."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Literal

from logos_design.model import Protocol
from logos_design.standard import number
from pydantic import BaseModel, ConfigDict

from logos_execution import doubts
from logos_execution.decide import COMPARISON, Claimed, Decision, decide
from logos_execution.family import ADJUSTMENTS
from logos_execution.forks import same_answer
from logos_execution.results import Item, Result

#: what the run of this comparison is named by among the checks beside the main run
CLEANINGS = "other_cleanings"
#: how the limitations it leaves are named
CHANGES, UNFINISHED = "cleaning_changes_answer", "cleanings_not_all_compared"
#: a value of the outcome nobody could say is real
DOUBTED = "outcome_value_in_doubt"


class Way(BaseModel):
    """One other way of cleaning. ``changed``: by choice, what it does that the approved cleaning
    does not, in words. ``state``: its table was ``run``; it is the ``same_table`` as one already
    run, for the columns and rows the plan reads, so its number is that one's; or it ``failed``,
    and ``why``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    changed: dict[str, str]
    state: Literal["run", "same_table", "failed"]
    why: str | None = None
    result: Result | None = None


def usable(body: dict[str, Any]) -> bool:
    """Whether the main run gave a number others can be set beside: one that passed the check of
    its code and that a second computation did not contradict."""
    return bool(
        (body.get("result") or {}).get("items")
        and (body.get("check") or {}).get("status") == "passed"
        and (body.get("recount") or {}).get("state") != "mismatch"
    )


def across(protocol: Protocol) -> bool:
    """Whether the locked family adjusts the main answer for the other hypotheses it tests."""
    family = protocol.family
    tested = [m for m in family.members if m.primary and m.claim != "exploratory"] if family else []
    return len(tested) > 1 and family.combine == "holm"


def _decisions(result: Result, protocol: Protocol, alpha: float) -> dict[str, Decision]:
    """Each result of one run read as the plan reads them, those of the design together. A
    comparison over too few periods to test gets no decision."""
    rule, how = protocol.analysis.rule, ADJUSTMENTS.get(protocol.analysis.multiplicity, "none")
    claims = [
        Claimed(key=i.key, design="d", member="", rule=rule, evidence=i.evidence)
        for i in result.items if i.evidence.tested or rule.template not in COMPARISON
    ]  # fmt: skip
    return {d.key: d for d in decide(claims, within={"d": how}, family=None, level="exploration",
                                     alpha=alpha)}  # fmt: skip


def _whole(result: Result, main: Result, protocol: Protocol) -> bool:
    """Whether a run gave what its results are read with: where the plan adjusts them for each
    other, one that is missing would make the others look surer than the plan has them."""
    held = {i.key for i in result.items}
    adjusted = protocol.analysis.multiplicity in ADJUSTMENTS
    return not adjusted or {i.key for i in main.items} <= held


def _moves(numbers: list[tuple[dict[str, str], float]], about: dict[str, str]) -> dict | None:
    """The choice that moves the number most by itself: the widest gap between two ways that
    differ in that choice alone. None when no choice moves it."""
    widest: dict[str, float] = {}
    for choice in about:
        alike: dict[frozenset, list[float]] = defaultdict(list)
        for changed, x in numbers:
            alike[frozenset((k, v) for k, v in changed.items() if k != choice)].append(x)
        widest[choice] = max((max(xs) - min(xs) for xs in alike.values()), default=0.0)
    if not widest or not (by := max(widest.values())):
        return None
    choice = next(k for k, v in widest.items() if v == by)
    return {"choice": about[choice], "by": by}


def _item(
    main: Item, one: Decision | None, ways: list[tuple[Way, dict[str, Decision]]],
    about: dict[str, str], protocol: Protocol,
) -> dict[str, Any]:  # fmt: skip
    first = one.estimate if one else main.evidence.estimate
    numbers = [({}, first)]
    other, same, none = [], 1, 0
    for way, decisions in ways:
        gave = way.result.items if way.result else []
        item = next((i for i in gave if i.key == main.key), None)
        if item is None:
            none += way.state != "failed"
            continue
        found = decisions.get(item.key)
        numbers.append((way.changed, found.estimate if found else item.evidence.estimate))
        if one is None and found is None or one and found and same_answer(found, one, protocol):
            same += 1
            continue
        other.append({
            "changed": list(way.changed.values()), "estimate": numbers[-1][1],
            "low": found and found.interval[0], "high": found and found.interval[1],
            "says": found and found.text,
        })  # fmt: skip
    estimates = [x for _, x in numbers]
    return {
        "result": main.key, "label": main.label, "estimate": first,
        "lowest": min(estimates), "highest": max(estimates),
        "with_a_number": len(numbers), "no_number": none,
        **({"same_answer": same, "other_answer": other} if one else {}),
        "moved_most_by": _moves(numbers, about),
    }  # fmt: skip


def _without(words: str, choice: str, first: dict[str, Decision], results: list[dict[str, Any]],
             read: list[tuple[Way, dict[str, Decision]]],
             protocol: Protocol) -> dict[str, Any]:  # fmt: skip
    """Each main number beside the one without the values in doubt, and with nothing else
    changed, and whether both give one answer; ``why`` where that way gave none."""
    way, gave = next((x for x in read if set(x[0].changed) == {choice}), (None, {}))
    beside = [
        {"result": r["result"], "label": r["label"], "estimate": r["estimate"],
         "without": one.estimate, "low": one.interval[0], "high": one.interval[1],
         "same_answer": same_answer(one, first[r["result"]], protocol)}
        for r in results if r["result"] in first and (one := gave.get(r["result"]))
    ]  # fmt: skip
    why = (way.why if way else "it was not run") or "it gave no number for this result"
    return {"values": words, "results": beside, **({} if beside else {"why": why})}


def compare(
    protocol: Protocol,
    main: Result,
    ways: list[Way],
    *,
    possible: int,
    about: dict[str, str],
    alpha: float,
    doubted: dict[str, str] | None = None,
) -> dict[str, Any]:
    """The frozen main result beside the same locked code on the other cleanings. ``possible``:
    how many ways the record leaves open, the approved one among them; ``ways``: the others that
    were tried; ``about``: each choice in words; ``doubted``: the choices that leave out values of
    the outcome nobody could say are real, those values in words."""
    states = [w.state for w in ways]
    first = _decisions(main, protocol, alpha)
    read = [
        (w, _decisions(w.result, protocol, alpha)) if w.result and _whole(w.result, main, protocol)
        else (w.model_copy(update={"result": None}), {}) for w in ways
    ]  # fmt: skip
    results = [_item(i, first.get(i.key), read, about, protocol) for i in main.items]
    return {
        "possible": possible,
        "run": 1 + states.count("run"),
        "same_table": states.count("same_table"),
        "failed": [{"changed": list(w.changed.values()), "why": w.why}
                   for w in ways if w.state == "failed"],
        "not_run": possible - 1 - len(ways),
        "choices": list(about.values()),
        "across": across(protocol),
        "results": results,
        **({"doubted": [_without(v, k, first, results, read, protocol) for k, v in doubted.items()]}
           if doubted else {}),
    }  # fmt: skip


def counted(found: dict[str, Any]) -> str:
    """How many of the possible ways gave a number, and what became of the others."""
    n, same, failed, left = found["possible"], found["same_table"], len(found["failed"]), found[
        "not_run"]  # fmt: skip
    rest = [f"{same} gave the plan the very same table as one already run"] * bool(same)
    rest += [f"{failed} could not be run"] * bool(failed)
    rest += [f"{left} {'was' if left == 1 else 'were'} not tried"] * bool(left)
    return (
        f"Of {n} ways of cleaning the record leaves open, the one used among them, the locked "
        f"code ran on {found['run']}" + "".join(f"; {x}" for x in rest) + "."
    )


def alone(found: dict[str, Any]) -> str:
    """What a reader is told of the rule where the locked family adjusts the main answer."""
    return " without its adjustment for the study's other hypotheses" if found["across"] else ""


def _numbers_without(results: list[dict[str, Any]]) -> str:
    """The numbers themselves, so the sentence stays true wherever it is copied."""
    said = "; ".join(
        (f"on {r['label']}, " if len(results) > 1 else "")
        + f"without it the number is {number(r['without'])} (range {number(r['low'])} to "
        f"{number(r['high'])}), beside {number(r['estimate'])} with it"
        + ("" if r.get("same_answer", True) else ", and the plan's rule then gives another answer")
        for r in results
    )
    return f"{said}."


def limits(found: dict[str, Any] | None) -> list[dict[str, str]]:
    """What the comparison limits in the report, in plain words: an answer that does not hold
    under every way that gave a number, groups that are not as they were drawn (``doubts``), and
    the ways nobody could compare."""
    if not found:
        return []
    out = [{"kind": DOUBTED, "text":
            f"Nobody could say whether {d['values']} is a real value or was written for an unknown "
            "one: the main number keeps it, and "
            + (_numbers_without(d["results"]) if d["results"] else
               f"there is no number without it ({d['why']}).")}
           for d in found.get("doubted") or []]  # fmt: skip
    out += doubts.limits(found.get("doubts"))
    several = len(found["results"]) > 1
    for r in found["results"]:
        if not r.get("other_answer"):
            continue
        on = f" on {r['label']}" if several else ""
        moved = r["moved_most_by"]
        out.append({"kind": CHANGES, "text":
            f"The answer{on} depends on how the data were cleaned: by the plan's own rule"
            f"{alone(found)}, {len(r['other_answer'])} of the {r['with_a_number']} ways of "
            "cleaning that gave a number do not give the answer of the way used."
            + (f" The choice that moves the number most: {moved['choice']}." if moved else "")
        })  # fmt: skip
    blank = [f" {r['label']}: ways that gave no number to read it by: {r['no_number']}."
             for r in found["results"] if r["no_number"]]  # fmt: skip
    if found["failed"] or found["not_run"] or blank:
        out.append({"kind": UNFINISHED, "text": counted(found) + "".join(blank) + " Whether the "
                    "answer holds under those with no number is not known."})  # fmt: skip
    return out
