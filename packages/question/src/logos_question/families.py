"""The families of questions and what each asks of the data.

The kind of a question is open: the researcher's own words, or a kind nobody listed. The
``family`` is the closed part code reads: the column roles the question needs, how many hypotheses
it may hold and how strong a claim it can carry. A kind that fits no family is ``other``: no role
is required and the ceiling is exploratory, so an unlisted kind is never refused, only bounded.

Exposure and outcome are the roles of the ``effect`` family only; no other family needs a pair.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal

Family = Literal[
    "describe",
    "monitor",
    "measure",
    "explore",
    "structure",
    "compare",
    "associate",
    "predict",
    "effect",
    "other",
]
FAMILIES: tuple[str, ...] = Family.__args__  # type: ignore[attr-defined]

#: The claims a finding can make, weakest first. A ceiling is one of them.
Claim = Literal["describe", "explore", "association", "adjusted_association", "causal"]
CLAIMS: tuple[str, ...] = Claim.__args__  # type: ignore[attr-defined]

#: The roles a question of the family must fill with at least one column.
REQUIRED_ROLES: dict[str, tuple[str, ...]] = {
    "describe": ("target",),
    "monitor": ("target",),
    "measure": ("target",),
    "explore": ("features",),
    "structure": ("features",),
    "compare": ("group", "measure"),
    "associate": ("x", "y"),
    "predict": ("target", "predictors"),
    "effect": ("exposure", "outcome"),
    "other": (),
}

#: The families whose answer a hypothesis states ahead; a question that asks how much or what is
#: there needs none: design answers the question itself.
NEEDS_HYPOTHESIS = frozenset({"compare", "associate", "predict", "effect", "other"})

#: The strongest claim the family can carry before anything lowers it. ``effect`` starts at an
#: adjusted association. One drawn at random is causal in the families of ``RANDOMISABLE``
#: (``rules.ceiling``).
CEILING: dict[str, str] = {
    "describe": "describe",
    "monitor": "describe",
    "measure": "describe",
    "explore": "explore",
    "structure": "explore",
    "compare": "association",
    "associate": "association",
    "predict": "association",
    "effect": "adjusted_association",
    "other": "explore",
}

#: the families a quoted random draw makes causal: the others compare nothing
RANDOMISABLE = ("effect", "compare", "associate")
#: the roles that name the outcome of a hypothesis
OUTCOME_ROLES = ("outcome", "target", "y", "measure")
#: the roles whose groups or amount a question compares
COMPARED_ROLES = ("exposure", "x", "group")
EXPOSURE_ROLES = ("exposure", "x", "predictors", "group", "features")


def outcomes(columns: Mapping[str, list[str]]) -> list[str]:
    """The columns that are the outcome."""
    return next((list(columns[r]) for r in OUTCOME_ROLES if columns.get(r)), [])


def compared(columns: Mapping[str, list[str]]) -> list[str]:
    """The columns whose groups or amount are compared; none for a prediction."""
    return sorted({c for role in COMPARED_ROLES for c in columns.get(role) or []})


def weaker(a: str, b: str) -> str:
    """The weaker of two claims."""
    return a if CLAIMS.index(a) <= CLAIMS.index(b) else b
