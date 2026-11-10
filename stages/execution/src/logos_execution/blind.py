"""The rule for every signal the agent can read before the unseal: it may read the exposure, the
covariates, the row count and how often the outcome is missing. It never reads the outcome together
with the exposure: no estimate, no relation, no fit criterion or diagnostic of a model that holds
both, no count of outcome by exposure cell. Such a reading is a function of the effect the
confirmatory analysis is meant to find, so the analyst would no longer be blind.

``require_blind`` is the one gate. The dry run passes its report through it before the report
reaches the workspace; a report with a field outside the list below is refused with a message that
names the field."""

from __future__ import annotations

from typing import Any

#: The fields a dry-run report may hold: row counts per step, variable kinds with their missing
#: counts, the missing share per exposure arm (a missing cell, never an outcome value), the drift
#: of the row count, the signals of the if-then tree (the share of incomplete rows and the sparse
#: levels of the exposure and the covariates) and the run time. ``flags`` holds only why a program
#: could not be built.
ALLOWED_FIELDS = frozenset(
    {"steps", "variables", "missingness", "flags", "seconds", "drift", "signals"}
)
#: The only flag a pre-unseal report may carry: the program does not build on these rows.
ALLOWED_FLAGS = frozenset({"not_computed"})
#: Names that carry a result or a reading of a model with outcome and exposure, at any depth.
RESULT_WORDS = frozenset(
    {
        "estimate",
        "coefficient",
        "ci_low",
        "ci_high",
        "p_value",
        "value",
        "statistic",
        "diagnostics",
        "fallback",
        "criterion",
        "aic",
        "bic",
        "cell_counts",
    }
)


class BlindBreach(ValueError):
    """A signal read before the unseal would show the outcome together with the exposure."""


def _names(node: Any) -> set[str]:
    if isinstance(node, dict):
        return set(node) | {name for value in node.values() for name in _names(value)}
    if isinstance(node, list):
        return {name for value in node for name in _names(value)}
    return set()


def require_blind(report: dict[str, Any]) -> dict[str, Any]:
    """``report`` itself when it holds only what the analyst may read while blind. Raises
    ``BlindBreach`` naming the offending fields otherwise."""
    extra = sorted(set(report) - ALLOWED_FIELDS)
    extra += sorted(f"flags.{n}" for n in set(report.get("flags") or {}) - ALLOWED_FLAGS)
    extra += sorted(_names(report) & RESULT_WORDS)
    if extra:
        raise BlindBreach(
            "a signal read before the unseal may use only the exposure, the covariates, the row "
            "count and the missing share of the outcome; it must not read the outcome together "
            f"with the exposure. Refused fields: {', '.join(dict.fromkeys(extra))}"
        )
    return report
