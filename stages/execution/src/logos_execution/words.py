"""The words of an answer, of a number and of its range: one place, read by the first page, the
appendix and the screens."""

from __future__ import annotations

from typing import Any

from logos_design.standard import coverage

#: the answer to what the hypothesis said, second to the finding itself
SIDE_ONLY = "on the side it said, but the size is not settled"
VERDICT = {
    "yes": "The result fits it.",
    "more_unclear_size": f"The result is {SIDE_ONLY}.",
    "no": "The result goes against it.",
    "inconclusive": "The data do not settle it.",
    "not_answerable": "No result answers it.",
}
#: why the data do not settle it, by the code of ``answer.causes``
OPEN = {
    "changes_across_folds": "the parts of the rows do not agree on the side",
    "one_fold_carries_it": "one part of the rows carries most of the difference",
    "too_imprecise": "the range is too wide for the size that matters",
    "adjusted_for_many_tests": "several results were read together, which asks more of each",
    "close_to_the_limit": "the number lies close to a limit of the rule",
    "comparisons_disagree": "its comparisons do not agree",
}


def number(x: float) -> str:
    """A number as a person says it: 1,491; 22.5; 0.034."""
    size = abs(x)
    if size >= 100 or x == 0:
        return f"{x:,.0f}"
    if size >= 1:
        return f"{x:,.1f}".removesuffix(".0")
    return f"{x:.2g}" if size >= 0.0001 else f"{x:.0e}"


def range_of(r: dict[str, Any]) -> str:
    """What the range of a result is called: "95% range", at the level its plan locked."""
    return f"{coverage(r.get('alpha', 0.05))} range"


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
        self.unit = " percentage points" if self.share else f" {unit}" if unit and means else ""
        self.positive = data.get("positive_class")
        self.times = 100.0 if self.share else 1.0
        self.lower_is_better = not (design.get("rule") or {}).get("higher_is_better", True)

    def of(self, r: dict[str, Any]) -> tuple[float, float, float] | None:
        if any(r.get(k) is None for k in ("estimate", "low", "high")):
            return None
        found = [float(r[k]) * self.times for k in ("estimate", "low", "high")]
        if self.share:  # a hundredth of a point is as fine as a person reads
            found = [round(x, 2) + 0.0 for x in found]
        return found[0], min(found[1:]), max(found[1:])

    def say(self, x: float) -> str:
        return f"{number(x)}{self.unit}"

    def exact(self, x: float, unit: bool = True) -> str:
        """The number as the appendix prints it: four figures, in the unit of the first page."""
        x *= self.times
        return (f"{x:,.0f}" if abs(x) >= 1000 else f"{x:.4g}") + (self.unit if unit else "")

    def result(self, r: dict[str, Any], size: float | None = None) -> str:
        """One estimate with its range, to four figures: "6.43 percentage points, 95% range 5.2
        to 7.5"."""
        out = f"{self.exact(r['estimate'])}, {self.range(r)}"
        return out + (f"; the size that matters is {self.exact(size)}" if size else "")

    def range(self, r: dict[str, Any]) -> str:
        low, high = (self.exact(r[k], False) for k in ("low", "high"))
        return f"{range_of(r)} {low} to {high}"


def verdict(a: dict[str, Any], bends: list[dict] | None = None) -> str:
    """The answer to what the hypothesis said: one sentence, the same wherever it is printed.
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
    """After a verdict that settles nothing: why, and the side the numbers alone are on."""
    out = "".join(f" {x[:1].upper()}{x[1:]}." for c in a.get("causes") or []
                  if (x := OPEN.get(c["code"])))  # fmt: skip
    sides = {"no" if x == "no" else "yes" for r in a["results"] if (x := r.get("leans"))}
    if len(sides) == 1:
        out += f" The estimate alone leans to {sides.pop()}: a lead to go by, not a conclusion."
    return out
