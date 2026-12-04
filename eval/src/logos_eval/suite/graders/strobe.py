"""Coverage of the STROBE items of the Methods and Results sections.

Each item points to a typed field of the package; the item is covered when that field holds a
value of the type. The count of items with no such field is the measure. The package's own
``quality.strobe`` is read only to say how far its self-report is from this count.
"""

from __future__ import annotations

from typing import Any

from logos_eval.suite import erp as E
from logos_eval.suite.graders.base import Check, Context, passed

#: (item, section, label, path of the typed field)
ITEMS: tuple[tuple[str, str, str, str], ...] = (
    ("4", "Methods", "study design", "protocol.specification.classification.methods"),
    ("5", "Methods", "setting and data source", "provenance.data.0.name"),
    ("6", "Methods", "participants and eligibility", "protocol.specification.exclusion_rule"),
    ("7", "Methods", "outcome definition", "protocol.specification.outcome.definition"),
    ("7b", "Methods", "exposure and adjustment variables", "protocol.specification.inputs"),
    ("8", "Methods", "measurement and data source", "provenance.data.0.sha256"),
    ("9", "Methods", "bias and sensitivity analyses", "results.confounding_sensitivity"),
    ("10", "Methods", "study size and split", "design.randomization.splits"),
    ("11", "Methods", "quantitative variables", "protocol.specification.metrics"),
    ("12a", "Methods", "statistical methods and adjustment", "protocol.specification.analyses"),
    ("12b", "Methods", "missing data", "protocol.specification.exclusion_rule"),
    ("12c", "Methods", "decision rule and alpha", "protocol.specification.decision_rule"),
    ("12d", "Methods", "software", "provenance.environments.0.library_versions"),
    ("13", "Results", "participants at each step", "figures.0.rows"),
    ("14", "Results", "descriptive data", "results.descriptives"),
    ("15", "Results", "outcome data", "results.observations"),
    ("16", "Results", "main results with interval", "results.comparisons"),
    ("17", "Results", "other analyses", "results.checks"),
)


def covered(erp: dict[str, Any]) -> tuple[list[str], list[str]]:
    have, missing = [], []
    for item, _, _, path in ITEMS:
        (have if E.filled(E.dig(erp, path)) else missing).append(item)
    return have, missing


def strobe_coverage(ctx: Context) -> Check:
    key = "strobe_coverage"
    if not ctx.erp:
        return passed(False, key, "nothing handed over", missing=len(ITEMS), of=len(ITEMS))
    have, missing = covered(ctx.erp)
    own = E.dig(ctx.erp, "quality.strobe.covered")
    said = f"; the package says it covers {len(own)} items" if own is not None else ""
    return passed(
        not missing,
        key,
        f"{len(have)} of {len(ITEMS)} Methods and Results items have a typed field; "
        f"missing {missing}{said}",
        missing=len(missing),
        of=len(ITEMS),
    )
