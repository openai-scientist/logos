"""The e-value ledger: per claim key, the product of the e-values of independent rows."""

import math
from typing import Any

#: The level the product is held against: promoted when the product reaches 1 / ALPHA.
ALPHA = 0.05


def _independence_key(record: dict[str, Any]) -> str | None:
    """What makes the rows of a record count once: a validation source is one set of rows in
    every snapshot; the confirmatory and reserve rows belong to one snapshot."""
    rows = record.get("evidence_rows")
    if not isinstance(rows, str) or not rows:
        return None
    if rows.startswith("validation:"):
        return rows
    return f"{record.get('snapshot_sha256')}:{rows}"


def e_products(
    records: list[dict[str, Any]], alpha: float = ALPHA
) -> dict[str, tuple[float, bool]]:
    """Per claim key: (product of the e-values of its records, promoted).

    A record enters when it has a numeric e-value, a claim key and ``evidence_rows``. Per claim
    key and independence key (see ``_independence_key``) only the first record in the order given
    counts, so evidence from the same rows is never multiplied twice and no record is picked for
    its size; the kept e-values multiply across independence keys. Give the records oldest
    first. Records without ``evidence_rows`` (those of older runs) are skipped, so they change
    nothing."""
    kept: dict[str, dict[str, float]] = {}
    for r in records:
        key, e, rows = r.get("claim_key"), r.get("e_value"), _independence_key(r)
        if not key or rows is None or not isinstance(e, int | float):
            continue
        kept.setdefault(str(key), {}).setdefault(rows, float(e))
    products = {k: math.prod(by_rows.values()) for k, by_rows in kept.items()}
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
