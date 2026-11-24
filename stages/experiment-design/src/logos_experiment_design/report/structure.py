"""The family structure of a plan: the level of every hypothesis, and the primary reported first."""

from typing import Any

GATEKEEPING = "none"
SECONDARY_CORRECTION = "holm"


def family_structure(hypotheses: list[dict[str, Any]], alpha: float) -> dict[str, Any]:
    """Holm across the whole family, the margin tests in the same step-down: no hypothesis waits
    for another, and the primary is the one reported first. ``secondary_power_alpha`` is the level
    every hypothesis is diagnosed at."""
    primary = [item["id"] for item in hypotheses if item.get("role") == "primary"]
    secondary = [item["id"] for item in hypotheses if item.get("role") != "primary"]
    return {
        "alpha": alpha,
        "secondary_power_alpha": alpha / len(hypotheses) if hypotheses else alpha,
        "primary": primary[0] if primary else "",
        "order": [*primary, *secondary],
        "gatekeeping": GATEKEEPING,
        "secondary_correction": SECONDARY_CORRECTION,
        "rule": (
            "Every hypothesis of the family, the primary included, is tested with the Holm "
            "correction at the same alpha, so no hypothesis waits for another and the order of "
            "the family does not change a verdict. The tests that an effect lies inside the "
            "margin (two one-sided tests) or at or beyond it join the tests against no effect "
            "in that one Holm step-down. For one hypothesis no effect, an effect inside the "
            "margin and an effect at or beyond it cannot be true together, so each step divides "
            "alpha by the number of hypotheses still holding a test not yet rejected, not by the "
            "number of tests; the chance of any false claim across the whole family, a wrong "
            "effect, a wrong inside or a wrong beyond, stays at alpha. The primary hypothesis is "
            "the one reported first. The design diagnosis measures the power of every hypothesis "
            "at alpha divided by the number of hypotheses, the level of the first step, which "
            "no test of the family meets below."
        ),
    }


def structure_problems(structure: dict[str, Any], hypotheses: list[dict[str, Any]]) -> list[str]:
    problems: list[str] = []
    ids = [item["id"] for item in hypotheses]
    primaries = [item["id"] for item in hypotheses if item.get("role") == "primary"]
    if len(primaries) != 1:
        problems.append(f"the plan needs exactly one primary hypothesis, it has {len(primaries)}")
    order = list(structure.get("order") or [])
    if sorted(order) != sorted(ids):
        problems.append("the family order must list every hypothesis exactly once")
    if primaries and (not order or order[0] != primaries[0]):
        problems.append("the primary hypothesis must come first in the family order")
    if structure.get("primary") != (primaries[0] if primaries else ""):
        problems.append("the family structure names a different primary hypothesis")
    if structure.get("gatekeeping") != GATEKEEPING:
        problems.append("the family must have no gatekeeping")
    if structure.get("secondary_correction") != SECONDARY_CORRECTION:
        problems.append("the correction across the family must be holm")
    return problems
