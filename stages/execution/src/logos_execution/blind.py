"""The rule for every signal the agent can read before the unseal: it may read the exposure, the
covariates, the row count and how often the outcome is missing. It never reads the outcome together
with the exposure: no estimate, no relation, no fit criterion or diagnostic of a model that holds
both, no count of outcome by exposure cell. Such a reading is a function of the effect the
confirmatory analysis is meant to find, so the analyst would no longer be blind.

``require_blind`` is the one gate. The dry run passes its report through it before the report
reaches the workspace. The report must have the shape below at every depth; a field the shape does
not name, or a value of another kind than the shape gives it, is refused with a message that names
its path. A field is judged by where it sits, never by its name."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

#: A number, a word, a yes or no, or None: never a mapping or a list.
SCALAR = "scalar"


@dataclass(frozen=True)
class Columns:
    """A mapping whose keys are column names, each holding ``value``."""

    value: Any


#: Everything a dry-run report may hold (``logos_execution.data.dryrun``): row counts per step,
#: variable kinds with their missing counts, the missing share per exposure arm and of the
#: incomplete rows against the complete ones (a missing cell, never an outcome value), why a
#: program could not be built, the run time, the drift of the row count and the signals of the
#: if-then tree (the share of incomplete rows and the sparse levels of the exposure and the
#: covariates). A mapping lists its allowed keys, a one-item list the shape of each item. None
#: stands in for any part.
REPORT_SHAPE: dict[str, Any] = {
    "steps": [{"step": SCALAR, "rows": SCALAR, "missing": Columns(SCALAR)}],
    "variables": Columns({"kind": SCALAR, "missing": SCALAR}),
    "missingness": {
        "experiment_id": SCALAR,
        "exposure": SCALAR,
        "arms_by": SCALAR,
        "arms": [
            {
                "arm": SCALAR,
                "rows": SCALAR,
                "any_missing": SCALAR,
                "outcome_missing": SCALAR,
                "any_share": SCALAR,
                "outcome_share": SCALAR,
            }
        ],
        "exposure_missing": SCALAR,
        "flag_at": SCALAR,
        "flag": SCALAR,
        "sentence": SCALAR,
        "complete_vs_incomplete": {
            "incomplete_rows": SCALAR,
            "complete_rows": SCALAR,
            "variables": [{"variable": SCALAR, "kind": SCALAR, "gap": SCALAR, "differs": SCALAR}],
            "differs": [SCALAR],
        },
        "covariate_sentence": SCALAR,
    },
    "flags": {"not_computed": SCALAR, "missing_columns": [SCALAR]},
    "seconds": SCALAR,
    "drift": SCALAR,
    "signals": {
        "incomplete_share": SCALAR,
        "sparse": [
            {
                "variable": SCALAR,
                "levels": [[SCALAR]],
                "levels_total": SCALAR,
                "smallest_other": SCALAR,
            }
        ],
    },
}


class BlindBreach(ValueError):
    """A signal read before the unseal would show the outcome together with the exposure."""


def _at(path: str, key: Any) -> str:
    return f"{path}.{key}" if path else str(key)


def _outside(node: Any, shape: Any, path: str) -> list[str]:
    """The paths in ``node`` that ``shape`` does not allow."""
    if node is None:
        return []
    if isinstance(shape, Columns):
        if not isinstance(node, dict):
            return [path]
        return [p for k, v in node.items() for p in _outside(v, shape.value, _at(path, k))]
    if isinstance(shape, dict):
        if not isinstance(node, dict):
            return [path]
        return [
            p
            for k, v in node.items()
            for p in (_outside(v, shape[k], _at(path, k)) if k in shape else [_at(path, k)])
        ]
    if isinstance(shape, list):
        if not isinstance(node, list):
            return [path]
        return [p for v in node for p in _outside(v, shape[0], f"{path}[]")]
    return [path] if isinstance(node, (dict, list)) else []


def require_blind(report: dict[str, Any]) -> dict[str, Any]:
    """``report`` itself when it holds only what the analyst may read while blind. Raises
    ``BlindBreach`` naming the offending fields otherwise."""
    extra = _outside(report, REPORT_SHAPE, "")
    if extra:
        raise BlindBreach(
            "a signal read before the unseal may use only the exposure, the covariates, the row "
            "count and the missing share of the outcome; it must not read the outcome together "
            f"with the exposure. Refused fields: {', '.join(dict.fromkeys(extra))}"
        )
    return report
