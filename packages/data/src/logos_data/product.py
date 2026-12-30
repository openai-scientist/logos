"""Versioned publication envelope shared by Workspace products."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any

SCHEMA = "logos.workspace-product/1"
#: The versions of the data handoff that Design reads; Data writes the last one.
#: 1.1: candidate_questions; 1.2: readiness.scoped; 1.3: limitations
HANDOFF_VERSIONS = ("1.2", "1.3")


def sha256(value: Any) -> str:
    text = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ProductDraft:
    product_schema: str
    result: dict[str, Any]
    inputs: list[dict[str, Any]] = field(default_factory=list)
    evidence: list[dict[str, Any]] = field(default_factory=list)
    judgments: list[dict[str, Any]] = field(default_factory=list)
    decisions: list[dict[str, Any]] = field(default_factory=list)
    exposure: list[dict[str, Any]] = field(default_factory=list)
    quality: dict[str, Any] = field(default_factory=dict)
    readiness: list[dict[str, Any]] = field(default_factory=list)
    constraints: list[dict[str, Any]] = field(default_factory=list)
    open_items: list[dict[str, Any]] = field(default_factory=list)


def seal_product(
    draft: ProductDraft,
    *,
    product: dict[str, Any],
    producer: dict[str, Any],
) -> dict[str, Any]:
    body = {"schema_version": SCHEMA, "product": product, "producer": producer, **asdict(draft)}
    # Detach caller-owned settings so later edits cannot change a published manifest in memory.
    body = json.loads(json.dumps(body, ensure_ascii=False, allow_nan=False))
    return {**body, "sha256": sha256(body)}


def verify_product(product: dict[str, Any]) -> bool:
    if product.get("schema_version") != SCHEMA:
        return False
    try:
        return product.get("sha256") == sha256({k: v for k, v in product.items() if k != "sha256"})
    except (TypeError, ValueError):
        return False
