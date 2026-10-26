"""The e-value ledger: per claim key, the product of a run's confirmatory e-values."""

import math
from typing import Any

#: The level the product is held against: promoted when the product reaches 1 / ALPHA.
ALPHA = 0.05


def e_products(
    records: list[dict[str, Any]], alpha: float = ALPHA
) -> dict[str, tuple[float, bool]]:
    """Per claim key: (product of the e-values of its confirmatory records, promoted). Records
    without a claim key or an e-value are skipped, so older records change nothing."""
    products: dict[str, float] = {}
    for r in records:
        key, e = r.get("claim_key"), r.get("e_value")
        if not key or not r.get("confirmatory") or not isinstance(e, int | float):
            continue
        products[str(key)] = products.get(str(key), 1.0) * float(e)
    return {k: (p, p >= 1 / alpha) for k, p in products.items()}


def claim_ledger(
    cited: list[str], records: list[dict[str, Any]], alpha: float = ALPHA
) -> tuple[float | None, bool]:
    """(e_product, promoted) of a claim that cites `cited` record ids: the smallest product among
    the claim keys of those records; (None, False) when none has a ledger entry."""
    products = e_products(records, alpha)
    keys = {
        str(r["claim_key"]) for r in records if r.get("record_id") in cited and r.get("claim_key")
    }
    found = [products[k] for k in keys if k in products]
    if not found:
        return None, False
    return min(found, key=lambda pair: pair[0])


def ledger_lines(records: list[dict[str, Any]], alpha: float = ALPHA) -> list[str]:
    """One line per claim key for the PI's records overview, in key order."""
    return [
        f"e-value {key}: product {product:.3g}, " + ("promoted" if promoted else "not promoted")
        for key, (product, promoted) in sorted(e_products(records, alpha).items())
        if math.isfinite(product)
    ]
