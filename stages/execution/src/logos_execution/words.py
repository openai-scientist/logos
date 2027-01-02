"""The words of an answer and of its range: one place, read by the first page, the
appendix and the screens."""

from __future__ import annotations

import re
from typing import Any

from logos_design.standard import alpha_of, coverage, exact, number

from logos_execution.decide import OPEN as UNSETTLED
from logos_execution.forks import MANY

#: the answer to what the hypothesis said, second to the finding itself. Each names the
#: hypothesis: it is printed beside the researcher's words too, where "it" read as those
SIDE_ONLY = "on the side the hypothesis said, but the size is not settled"
VERDICT = {
    "yes": "The result fits the hypothesis.",
    "more_unclear_size": f"The result is {SIDE_ONLY}.",
    "no": "The result goes against the hypothesis.",
    "inconclusive": "The data do not settle the hypothesis.",
    "not_answerable": "No result answers the hypothesis.",
}
#: why the data do not settle it, by the code of ``answer.causes``
OPEN = {
    # the two of the folds: old records only
    "changes_across_folds": "the parts of the rows do not agree on the side",
    "one_fold_carries_it": "one part of the rows carries most of the difference",
    "too_imprecise": "the range is too wide for the size that matters",
    "adjusted_for_many_tests": "several results were read together, which asks more of each",
    "comparisons_disagree": "its comparisons do not agree",
}


#: each answer of a study, as a person would say it after "if the answer is"
SAID = {"yes": "yes", "more_unclear_size": "yes, of a size not settled", "no": "no",
        "inconclusive": "not settled", "not_answerable": "not answerable"}  # fmt: skip


def actions(purpose: dict[str, Any]) -> list[dict[str, Any]]:
    """What the person said the answer would lead to: each ``action`` with the answers they tied it
    to (``when``), empty where nobody said. A and B are names: neither means the answer is yes."""
    return [{"action": purpose[f"if_{k}"], "when": list(purpose.get(f"{k}_when") or [])}
            for k in ("a", "b") if purpose.get(f"if_{k}")]  # fmt: skip


def led_to(found: list[dict[str, Any]]) -> str:
    """The ``actions`` in one sentence, before any answer is known."""
    text = "; ".join(
        (f"if the answer is {' or '.join(SAID[w] for w in x['when'])}, " if x["when"] else "")
        + x["action"].rstrip(".")
        for x in found
    )
    untied = len(found) > 1 and not any(x["when"] for x in found)
    return text + (" (nobody said which answer leads to which)" if untied else "")


def range_of(r: dict[str, Any]) -> str:
    """What the range of a result is called: "95% range", at the level its plan locked."""
    return f"{coverage(alpha_of(r))} range"


class Scale:
    """How a design's numbers are said: the unit its outcome was recorded in, percentage points
    for a share, and the sign as compared: the first minus the second, whichever side is better."""

    def __init__(self, design: dict[str, Any], data: dict[str, Any]) -> None:
        said = design.get("estimand") or {}
        self.share = said.get("measure") == "risk_difference"
        self.outcome = design.get("outcome") or data.get("outcome") or "the outcome"
        known = {m.get("column"): m for m in data.get("dictionary") or []}
        unit = (known.get(self.outcome) or {}).get("unit")
        means = said.get("measure") == "mean_difference"
        # a difference of 2 between two percentages is not "2 percent"
        points = self.share or means and re.fullmatch(r"\s*(%|per ?cent)\s*", unit or "", re.I)
        self.unit = " percentage points" if points else f" {unit}" if unit and means else ""
        self.positive = data.get("positive_class")
        self.times = 100.0 if self.share else 1.0
        self.lower_is_better = not (design.get("rule") or {}).get("higher_is_better", True)

    @property
    def raw_unit(self) -> str | None:
        """The unit of the numbers as the record holds them, before a share is said in points."""
        return "a share, 0 to 1" if self.share else self.unit.strip() or None

    def of(self, r: dict[str, Any]) -> tuple[float, float, float] | None:
        if any(r.get(k) is None for k in ("estimate", "low", "high")):
            return None
        found = [float(r[k]) * self.times for k in ("estimate", "low", "high")]
        if self.share:  # the noise of the multiplication, never a small share itself
            found = [round(x, 9) + 0.0 for x in found]
        return found[0], min(found[1:]), max(found[1:])

    def say(self, x: float) -> str:
        return f"{number(x)}{self.unit}"

    def exact(self, x: float, unit: bool = True) -> str:
        """The number as the appendix prints it: four figures, in the unit of the first page."""
        return exact(x * self.times) + (self.unit if unit else "")

    def result(self, r: dict[str, Any], size: float | None = None) -> str:
        """One estimate with its range, to four figures: "6.43 percentage points, 95% range 5.2
        to 7.5"."""
        out = f"{self.exact(r['estimate'])}, {self.range(r)}"
        return out + (f"; the size that matters is {self.exact(size)}" if size else "")

    def range(self, r: dict[str, Any]) -> str:
        low, high = (self.exact(r[k], False) for k in ("low", "high"))
        return f"{range_of(r)} {low} to {high}"


#: what a comparison found, by the code of ``answer.otherwise``, where the code names no side
_FOUND = {
    "equivalent": "no difference of the size that matters",
    "inconclusive": "no clear answer",
    "one_side_fits": "a difference within the size it named",
    "one_side_against": "a difference beyond the size it named",
    "one_side_open": "no clear answer on the size it named",
}


def _found(code: str, estimate: float, share: bool) -> str:
    """What a comparison found, with its number where it found a side."""
    at = number(abs(estimate) * (100 if share else 1)) + " percentage points" * share
    return _FOUND.get(code) or f"{at} {code.partition('_')[0]}"


def _no_more(x: dict[str, Any]) -> str:
    """What a check that changes what is compared leaves of the main answer."""
    if x["found"] in UNSETTLED:
        return "not clear any more"
    if x["found"].partition("_")[0] == x["main_found"].partition("_")[0]:
        return "not surely by the size that matters"
    return _found(x["found"], x["estimate"], x["share"])


def listed(names: list[str]) -> str:
    """Columns in a sentence: named when few, counted when many."""
    if len(names) > MANY:
        return f"{len(names)} columns"
    return " and ".join(filter(None, [", ".join(names[:-1]), names[-1]]))


def both(a: dict[str, Any]) -> str:
    """What the main comparison found and what the checks that answer otherwise did, in one
    sentence for each result; empty where none does. "But" is for a check that holds more columns
    equal or reads other rows; one that leaves columns out shows what holding them does."""
    results, out = a.get("results") or [], []
    for r in results:
        beside = [x for x in a.get("otherwise") or [] if x["result"] == r["key"]]
        if not beside:
            continue
        first = beside[0]
        text = _found(first["main_found"], r["estimate"], first["share"])
        text = f"{first['label']}: {text}" if results[1:] else text[:1].upper() + text[1:]
        text += " in the main comparison"
        doubts: dict[str, list[str]] = {}
        for x in sorted(beside, key=lambda x: not x["holds_too"]):
            how = [f"with {listed(x['holds_too'])} held equal too"] if x["holds_too"] else []
            how += [f"on the rows where {x['rows']}"] if x["rows"] else []
            if how:
                doubts.setdefault(_no_more(x), []).append(" ".join(how))
        if doubts:
            told = (f"{k} {' or '.join(dict.fromkeys(v))}" for k, v in doubts.items())
            text += f", but {', and '.join(told)}"
        # of those that only leave columns out, the one that leaves out the fewest says it
        less = sorted((x for x in beside if x["leaves_out"]), key=lambda x: len(x["leaves_out"]))
        for x in less[:1]:
            text += f"; before taking {listed(x['leaves_out'])} into account it looked like "
            text += _found(x["found"], x["estimate"], x["share"])
        for x in beside:
            if not (x["holds_too"] or x["rows"] or x["leaves_out"]):
                found = _found(x["found"], x["estimate"], x["share"])
                text += f"; the planned check “{x['name']}” found {found}"
        out.append(f"{text}.")
    return " ".join(out)


def verdict(a: dict[str, Any], bends: list[dict] | None = None) -> str:
    """The answer to what the hypothesis said, the same wherever it is printed, with the planned
    checks that answer otherwise (``both``)."""
    return f"{_fits(a, bends)} {both(a)}".rstrip()


def _fits(a: dict[str, Any], bends: list[dict] | None) -> str:
    """How the answer stands to the hypothesis.
    ``bends``: the relations of its results that clearly bend, when the answer does not hold
    them."""
    if bends is None:
        bends = [r["bend"] for r in a["results"] if (r.get("bend") or {}).get("clear")]
    said, size = VERDICT[a["answer"]], a.get("size_that_matters")
    found = [r for r in a["results"] if r.get("estimate") is not None]
    if a["answer"] == "no" and size and found and all(
        max(abs(r["low"]), abs(r["high"])) < size for r in found
    ):  # fmt: skip
        # "goes against it" beside a range above zero reads as a contradiction
        read = [r.get("together") or r for r in found]
        if all(r["low"] > 0 or r["high"] < 0 for r in read):
            other = "on the other side and " if any(r.get("opposite") for r in found) else ""
            return f"There is a difference, but it is {other}smaller than the size that matters."
        return "The difference, if there is one, is smaller than the size that matters."
    if any(b["below"][0] * b["above"][0] < 0 for b in bends):
        return "That can hold in one part only: the two parts go opposite ways."
    return said + (" That is read on the one line; the parts say more." if bends else "")


def left_open(a: dict[str, Any]) -> str:
    """After a verdict that settles nothing: why, as far as its numbers show it."""
    return "".join(f" {x[:1].upper()}{x[1:]}." for c in a.get("causes") or []
                   if (x := OPEN.get(c["code"])))  # fmt: skip
