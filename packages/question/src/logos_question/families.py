"""The families of questions and what each asks of the data.

The kind of a question is open: the researcher's own words, or a kind nobody listed. The
``family`` is the closed part code reads: the column roles the question needs, how many hypotheses
it may hold and how strong a claim it can carry. A kind that fits no family is ``other``: no role
is required and the ceiling is exploratory, so an unlisted kind is never refused, only bounded.

Exposure and outcome are the roles of the ``effect`` family only; no other family needs a pair.
"""

from __future__ import annotations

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

#: The fewest and the most hypotheses a question of the family holds: one main hypothesis and
#: up to three rivals with a different prediction, in the shape the question takes (what a
#: description will show, which method does better, which structure holds, an effect). No rival
#: is padded in when the evidence leaves none.
CANDIDATES = (1, 4)
HYPOTHESES: dict[str, tuple[int, int]] = {
    family: CANDIDATES
    for family in (
        "describe", "monitor", "measure", "explore", "structure",
        "compare", "associate", "predict", "effect", "other",
    )
}  # fmt: skip

#: The strongest claim the family can carry before anything lowers it. ``effect`` starts at an
#: adjusted association: a causal claim needs more (``rules.ceiling``).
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

#: The families a dataset of unknown domain still allows: nobody knows what its columns mean, so
#: only their structure can be described.
WITHOUT_DOMAIN: frozenset[str] = frozenset({"describe", "explore", "structure"})


def weaker(a: str, b: str) -> str:
    """The weaker of two claims."""
    return a if CLAIMS.index(a) <= CLAIMS.index(b) else b


#: The four forms a hypothesis takes: effect (a factor changes the outcome, by a size), performance
#: (a model predicts or classifies at least this well), structure (the data holds these groups or
#: this shape), equivalence (two things differ by less than the smallest difference that matters).
FORMS: tuple[str, ...] = ("effect", "performance", "structure", "equivalence")
