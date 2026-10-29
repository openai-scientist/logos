"""The e-value ledger: per claim key, the product of the e-values of independent rows."""

import math
import sys
from collections.abc import Iterable
from typing import Any

#: The level the product is held against: promoted when the product reaches 1 / ALPHA.
ALPHA = 0.05


def e_products(
    records: list[dict[str, Any]], alpha: float = ALPHA
) -> dict[str, tuple[float, bool]]:
    """Per claim key: (product of the e-values of its records, promoted).

    ``evidence_rows`` (``<kind>:<sha256 of the file>[:<split digest>]``) names the rows a
    record's test used. Rows are owned per file: every record with ``evidence_rows`` gives
    ownership of its file, whatever its e-value or claim key, and the first engine run that used
    the file owns every set of rows of it (the engine run is the part of ``record_id`` before the
    ``/``), because rows a run has unsealed can no longer give fresh evidence to a later run, even
    when it splits them differently. A record enters the product only when its run owns its file
    and it has a numeric e-value and a claim key. Per claim key and rows value only the first such
    record in the order given counts, so no record is picked for its size; the kept e-values
    multiply across rows values. The product is capped at the largest float, so it is always
    finite. Give the records oldest first. A record without ``evidence_rows``, or with a value
    that has no ``:`` (written by an earlier version), is skipped, so it changes nothing."""
    owner: dict[str, str] = {}
    kept: dict[str, dict[str, float]] = {}
    for r in records:
        rows = r.get("evidence_rows")
        if not isinstance(rows, str) or ":" not in rows:
            continue
        file = rows.split(":")[1]
        run = str(r.get("record_id") or "").partition("/")[0]
        if owner.setdefault(file, run) != run:
            continue
        key, e = r.get("claim_key"), r.get("e_value")
        if not key or not isinstance(e, int | float) or math.isnan(e):
            continue
        kept.setdefault(str(key), {}).setdefault(rows, min(float(e), sys.float_info.max))
    products = {k: _product(by_rows.values()) for k, by_rows in kept.items()}
    return {k: (p, p >= 1 / alpha) for k, p in products.items()}


def _product(factors: Iterable[float]) -> float:
    """The product of ``factors``, capped at the largest float instead of overflowing to inf."""
    product = 1.0
    for factor in factors:
        product = min(product * factor, sys.float_info.max)
    return product


def claim_ledger(
    cited: list[str], records: list[dict[str, Any]], alpha: float = ALPHA, unreadable: int = 0
) -> tuple[float | None, bool]:
    """(e_product, promoted) of a claim that cites `cited` record ids: the smallest product among
    the claim keys of those records; (None, False) when none has a ledger entry. When
    ``unreadable`` records artifacts could not be read the first run on a set of rows may be
    unknown, so the product is incomplete: (None, False)."""
    if unreadable:
        return None, False
    products = e_products(records, alpha)
    keys = {
        str(r["claim_key"]) for r in records if r.get("record_id") in cited and r.get("claim_key")
    }
    found = [products[k] for k in keys if k in products]
    if not found:
        return None, False
    return min(found, key=lambda pair: pair[0])


def ledger_lines(
    records: list[dict[str, Any]], alpha: float = ALPHA, unreadable: int = 0
) -> list[str]:
    """One line per claim key for the PI's records overview, in key order. When ``unreadable``
    records artifacts could not be read, one line says the products are incomplete instead."""
    if unreadable:
        return [
            f"e-value ledger incomplete: {unreadable} records artifact(s) could not be read, "
            "so no product is stated and no claim is promoted"
        ]
    return [
        f"e-value {key}: product {product:.3g}, " + ("promoted" if promoted else "not promoted")
        for key, (product, promoted) in sorted(e_products(records, alpha).items())
        if math.isfinite(product)
    ]
