"""What the result package shows of the facts a Writing Bank threat's signals name.

The bank gives a threat ``signals``: conditions on one fact of a study, each a count, that show
the threat may apply (a study that runs each condition once shows the threat of single-run
variance). The bank names the facts and holds the conditions; code computes each fact from the
package the same way for every study, and says which conditions hold. A signal that holds brings
its threat to the reader of the threats even when the bank ties it to neither the design nor a
step, and the reader answers it: a threat whose signal holds is not set aside without a ground
that cites the fact. A signal never decides that a threat applies.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable
from typing import Any

from logos_writing.studies import grid_of, study_of

#: Where the facts are kept in the record a reader of the threats cites: ``signals.<fact>``.
RECORD_KEY = "signals"


def _compared(pkg: Any) -> set[str]:
    return {
        t for c in pkg.results.comparisons for t in (c.target_treatment_id, c.control_treatment_id)
    }


def runs_per_condition(pkg: Any) -> int | None:
    """The fewest runs any compared condition has in the design (each job is one run)."""
    # within a study: the runs of another study repeat nothing of this one
    count = Counter((study_of(j), j.treatment_id) for j in pkg.design.jobs)
    compared = _compared(pkg) or {t for _, t in count}
    found = [n for (_, t), n in count.items() if t in compared]
    return min(found) if found else None


def datasets(pkg: Any) -> int | None:
    found = len(pkg.provenance.data)
    return found or None


def _confirmatory(pkg: Any) -> list[Any]:
    return [
        a
        for a in pkg.protocol.specification.analyses
        if a.analysis_class == "confirmatory" and a.decision is not None
    ]


def confirmatory_tests(pkg: Any) -> int:
    return len(_confirmatory(pkg))


def inconclusive(lo: float, hi: float, rule: Any) -> bool:
    """Whether an interval holds both the null value and the smallest effect the rule counts."""
    null = rule.null_value
    if rule.min_effect is None:
        return lo <= null < hi if rule.direction == "greater" else lo < null <= hi
    if rule.direction == "greater":
        return lo <= null and hi >= null + rule.min_effect
    return hi >= null and lo <= null - rule.min_effect


def inconclusive_tests(pkg: Any) -> int:
    """The confirmatory analyses whose primary interval cannot tell no effect from a meaningful
    one."""
    rules = {a.analysis_id: a.decision for a in _confirmatory(pkg)}
    return len(
        {
            c.analysis_id
            for c in pkg.results.comparisons
            if c.role == "primary"
            and c.analysis_id in rules
            and None not in (c.ci_low, c.ci_high)  # a spread over the folds is no interval
            and inconclusive(c.ci_low, c.ci_high, rules[c.analysis_id])
        }
    )


def violated_assumptions(pkg: Any) -> int:
    return sum(1 for c in pkg.results.checks if c.status == "violated")


def unplanned_analyses(pkg: Any) -> int:
    return len(pkg.results.added_analyses)


def untuned_comparisons(pkg: Any) -> int:
    """The compared pairs in which one condition was tuned and the other was not, counted in each
    study."""
    known = {t.treatment_id for t in pkg.protocol.specification.treatments}
    pairs = {
        (study_of(c), frozenset((c.target_treatment_id, c.control_treatment_id)))
        for c in pkg.results.comparisons
        if c.target_treatment_id in known and c.control_treatment_id in known
    }

    def tuned(treatment: str, study: str | None) -> bool:
        return any(len(values) > 1 for values in grid_of(pkg, treatment, study).values())

    return sum(1 for study, p in pairs if len({tuned(t, study) for t in p}) == 2)


#: How each fact the bank names is computed from the package.
FACTS: dict[str, Callable[[Any], int | None]] = {
    "runs_per_condition": runs_per_condition,
    "datasets": datasets,
    "confirmatory_tests": confirmatory_tests,
    "inconclusive_tests": inconclusive_tests,
    "violated_assumptions": violated_assumptions,
    "unplanned_analyses": unplanned_analyses,
    "untuned_comparisons": untuned_comparisons,
}


def study_facts(pkg: Any) -> dict[str, int]:
    """Every fact the package lets code compute; a fact it cannot is left out."""
    out = {}
    for name, compute in FACTS.items():
        value = compute(pkg)
        if value is not None:
            out[name] = value
    return out


def holding(threat: dict[str, Any], facts: dict[str, int]) -> list[dict[str, Any]]:
    """The signals of a threat that hold for the study, each with the fact's value. A signal on
    a fact code does not compute never holds."""
    out = []
    for s in threat.get("signals") or []:
        value = facts.get(s.get("fact"))
        if value is None:
            continue
        low, high = s.get("atLeast"), s.get("atMost")
        if (low is not None and value >= low) or (high is not None and value <= high):
            out.append(
                {
                    "fact": s["fact"],
                    "value": value,
                    "ref": f"{RECORD_KEY}.{s['fact']}",
                    "means": s.get("means", ""),
                }
            )
    return out
