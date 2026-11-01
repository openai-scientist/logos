"""The e-value ledger: per claim group, the product of the e-values of independent rows."""

import math
import sys
from collections.abc import Hashable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

#: The level the product is held against: promoted when the product reaches 1 / ALPHA.
ALPHA = 0.05

#: What the e-BH flag of a group says, in the words shown next to it.
E_BH_MEANING = (
    "e-BH keeps the false discovery rate at alpha across all claim groups of the project, with no "
    "assumption of independence between them; it is evidence, not a verdict"
)

#: A claim group: its claim key and its claim scope (None for a record written without one).
Group = tuple[str, str | None]


@dataclass(frozen=True)
class Entry:
    """One claim group: ``product`` of its ``factors`` e-values, ``promoted`` when it reaches
    1 / alpha, ``e_bh_discovery`` when e-BH rejects it among the ``groups`` groups of the project
    at ``alpha``."""

    product: float
    factors: int
    promoted: bool
    e_bh_discovery: bool
    groups: int
    alpha: float


def e_bh(products: Mapping[Hashable, float], alpha: float = ALPHA) -> set[Hashable]:
    """The e-BH procedure (Wang and Ramdas 2022): with the K e-values sorted in descending order,
    ``k*`` is the largest k with ``e_(k) >= K / (k * alpha)``, and the ``k*`` largest are rejected.
    It controls the false discovery rate at ``alpha`` for any dependence between the e-values."""
    ranked = sorted(products.items(), key=lambda item: item[1], reverse=True)
    groups = len(ranked)
    best = max(
        (k for k, (_, e) in enumerate(ranked, start=1) if e >= groups / (k * alpha)), default=0
    )
    return {name for name, _ in ranked[:best]}


def _label(group: Group) -> str:
    key, scope = group
    return key if scope is None else f"{key} @{scope}"


def _factors(records: list[dict[str, Any]]) -> dict[Group, dict[str, float]]:
    """Per claim group the kept e-value of each rows value; a group whose records have no e-value
    is there with no factor, a product of 1.

    ``evidence_rows`` (``<kind>:<sha256 of the file>[:<split digest>]``) names the rows a
    record's test used. Rows are owned per file: every record with ``evidence_rows`` gives
    ownership of its file, whatever its e-value or claim key, and the first engine run that used
    the file owns every set of rows of it (the engine run is the part of ``record_id`` before the
    ``/``), because rows a run has unsealed can no longer give fresh evidence to a later run, even
    when it splits them differently. A record enters a group only when its run owns its file and
    it has a claim key; it adds a factor only with a numeric e-value. Per group and rows value
    only the first such record in the order given counts, so no record is picked for its size.
    The group is the claim key and the claim scope: records of one key with different scopes are
    different claims and never multiply, and a record without a scope is a group of its own. A
    record without ``evidence_rows``, or with a value that has no ``:`` (written by an earlier
    version), is skipped, so it changes nothing."""
    owner: dict[str, str] = {}
    kept: dict[Group, dict[str, float]] = {}
    for r in records:
        rows = r.get("evidence_rows")
        if not isinstance(rows, str) or ":" not in rows:
            continue
        file = rows.split(":")[1]
        run = str(r.get("record_id") or "").partition("/")[0]
        if owner.setdefault(file, run) != run:
            continue
        key, e = r.get("claim_key"), r.get("e_value")
        if not key:
            continue
        factors = kept.setdefault(_group_of(r), {})
        if isinstance(e, int | float) and not math.isnan(e):
            factors.setdefault(rows, min(float(e), sys.float_info.max))
    return kept


def _group_of(record: Mapping[str, Any]) -> Group:
    scope = record.get("claim_scope")
    return str(record["claim_key"]), str(scope) if scope else None


def _product(factors: Iterable[float]) -> float:
    """The product of ``factors``, capped at the largest float instead of overflowing to inf."""
    product = 1.0
    for factor in factors:
        product = min(product * factor, sys.float_info.max)
    return product


def ledger_groups(records: list[dict[str, Any]], alpha: float = ALPHA) -> dict[Group, Entry]:
    """Every claim group of the project with its product, its promotion and its e-BH decision.
    The products multiply across rows values and are capped at the largest float, so they are
    always finite. K of e-BH counts every group, also one whose product is below 1 or whose
    records have no e-value. Give the records oldest first."""
    factors = _factors(records)
    products = {group: _product(by_rows.values()) for group, by_rows in factors.items()}
    discovered = e_bh(products, alpha)
    return {
        group: Entry(
            product,
            len(factors[group]),
            product >= 1 / alpha,
            group in discovered,
            len(products),
            alpha,
        )
        for group, product in products.items()
    }


def e_products(
    records: list[dict[str, Any]], alpha: float = ALPHA
) -> dict[str, tuple[float, bool]]:
    """Per claim group that has an e-value (the claim key, then ``@<scope>`` when its records
    have one): (product of the e-values of its records, promoted)."""
    return {
        _label(group): (entry.product, entry.promoted)
        for group, entry in ledger_groups(records, alpha).items()
        if entry.factors
    }


def claim_entry(
    cited: list[str], records: list[dict[str, Any]], alpha: float = ALPHA, unreadable: int = 0
) -> Entry | None:
    """The entry of a claim that cites `cited` record ids: the smallest product among the claim
    groups of those records that have an e-value; None when none has. When ``unreadable``
    records artifacts could not be read the first run on a set of rows may be unknown, so the
    ledger is incomplete: None."""
    if unreadable:
        return None
    entries = ledger_groups(records, alpha)
    groups = {_group_of(r) for r in records if r.get("record_id") in cited and r.get("claim_key")}
    found = [entries[g] for g in groups if g in entries and entries[g].factors]
    return min(found, key=lambda entry: entry.product) if found else None


def claim_ledger(
    cited: list[str], records: list[dict[str, Any]], alpha: float = ALPHA, unreadable: int = 0
) -> tuple[float | None, bool]:
    """(e_product, promoted) of a claim that cites `cited` record ids; (None, False) when it has
    no ledger entry or the ledger is incomplete (see ``claim_entry``)."""
    entry = claim_entry(cited, records, alpha, unreadable)
    return (None, False) if entry is None else (entry.product, entry.promoted)


def ledger_lines(
    records: list[dict[str, Any]], alpha: float = ALPHA, unreadable: int = 0
) -> list[str]:
    """One line per claim group that has an e-value, for the PI's records overview, in key order,
    then one line that says what the e-BH flag controls. When ``unreadable`` records artifacts
    could not be read, one line says the products are incomplete instead."""
    if unreadable:
        return [
            f"e-value ledger incomplete: {unreadable} records artifact(s) could not be read, "
            "so no product is stated and no claim is promoted"
        ]
    entries = ledger_groups(records, alpha)
    lines = [
        f"e-value {_label(group)}: product {entry.product:.3g}, "
        + ("promoted" if entry.promoted else "not promoted")
        + ", "
        + ("e-BH discovery" if entry.e_bh_discovery else "no e-BH discovery")
        for group, entry in sorted(entries.items(), key=lambda item: _label(item[0]))
        if entry.factors and math.isfinite(entry.product)
    ]
    if lines:
        lines.append(f"{E_BH_MEANING} (K = {len(entries)} groups, alpha = {alpha:g})")
    return lines
