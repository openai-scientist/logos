"""The family structure of a plan: which hypothesis is tested first, and at what level."""

from typing import Any

GATEKEEPING = "fixed_sequence"
SECONDARY_CORRECTION = "holm"


def family_structure(hypotheses: list[dict[str, Any]], alpha: float) -> dict[str, Any]:
    """Fixed-sequence gatekeeping: the primary first, then the secondaries with Holm."""
    primary = [item["id"] for item in hypotheses if item.get("role") == "primary"]
    secondary = [item["id"] for item in hypotheses if item.get("role") != "primary"]
    return {
        "alpha": alpha,
        "secondary_power_alpha": alpha / len(secondary) if secondary else alpha,
        "primary": primary[0] if primary else "",
        "order": [*primary, *secondary],
        "gatekeeping": GATEKEEPING,
        "secondary_correction": SECONDARY_CORRECTION,
        "rule": (
            "The primary hypothesis is tested first at the full alpha; the secondary hypotheses "
            "are tested with the Holm correction at the same alpha, and only when the primary "
            "hypothesis is supported. The design diagnosis measures the power of the primary at "
            "alpha and the power of each secondary at alpha divided by the number of secondary "
            "hypotheses, the conservative Bonferroni bound of the Holm level."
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
        problems.append("the gatekeeping must be fixed_sequence")
    if structure.get("secondary_correction") != SECONDARY_CORRECTION:
        problems.append("the secondary correction must be holm")
    return problems


def adjusted_alphas(structure: dict[str, Any]) -> dict[str, str]:
    """A plain description of the level each hypothesis is tested at."""
    alpha = structure.get("alpha")
    primary = structure.get("primary")
    result: dict[str, str] = {}
    for hid in structure.get("order", []):
        if hid == primary:
            result[hid] = f"tested first at alpha {alpha}"
        else:
            result[hid] = (
                f"tested with the Holm correction at alpha {alpha}, "
                "only after the primary hypothesis is supported; its power is diagnosed at alpha "
                f"{structure.get('secondary_power_alpha', alpha)}"
            )
    return result
