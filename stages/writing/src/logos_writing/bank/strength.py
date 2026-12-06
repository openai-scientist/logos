"""The allowed strength of one claim, as the bank computes it (``src/core/query/strength.ts``:
``allowedFromMatrix``, ``withRuleCaps``). Logos spec 11, WB-501.

The claim x evidence matrix is read at the claim type and the effective evidence level (the start
level moved by the modifiers, at most ``maxNetShift`` net), then lowered by every style and rule
cap that applies; the lowest wins. The matrix advises: a result here never blocks on its own
(WB-505); logos takes the lower of it and its own ceiling (WB-502).
"""

from __future__ import annotations

from typing import Any

from logos_writing.bank.data import (
    Bank,
    BankQueryError,
    meets_status,
    shift_evidence,
    weakest,
)


def matrix_for(bank: Bank, discipline: str, min_status: str = "draft") -> dict[str, Any] | None:
    """The matrix of the discipline, else ``general``, else the first one at the asked status."""
    matrices = [m for m in bank.entries("matrix") if meets_status(m["status"], min_status)]
    return (
        next((m for m in matrices if m.get("discipline") == discipline), None)
        or next((m for m in matrices if m.get("discipline") == "general"), None)
        or (matrices[0] if matrices else None)
    )


def allowed_from_matrix(
    bank: Bank,
    query: dict[str, Any],
    *,
    discipline: str,
    journal_styles: list[str],
    reasons: list[dict[str, Any]],
    resolved: list[dict[str, Any]] | None = None,
    min_status: str = "draft",
) -> dict[str, Any] | None:
    """``query``: ``claimType`` and ``evidenceLevel`` or ``evidenceType``, optional ``modifiers``
    and ``style``. None when the release has no matrix at the asked status."""
    resolved = [] if resolved is None else resolved
    claim_type = bank.resolve("claim-types", "claimType", query["claimType"], resolved)
    if query.get("evidenceLevel") is not None:
        start = bank.resolve("evidence-levels", "evidenceLevel", query["evidenceLevel"], resolved)
        start_from = "evidenceLevel"
        if query.get("evidenceType") is not None:
            bank.resolve("evidence-types", "evidenceType", query["evidenceType"], resolved)
    else:
        type_id = bank.resolve("evidence-types", "evidenceType", query["evidenceType"], resolved)
        kind = bank.get("evidence-types", type_id) or {}
        start = (kind.get("baseLevelBy") or {}).get(discipline) or kind["baseLevel"]
        start_from = "evidenceType"
    style = (
        bank.resolve("styles", "style", query["style"], resolved) if query.get("style") else None
    )

    matrix = matrix_for(bank, discipline, min_status)
    if matrix is None:
        reasons.append({"code": "no_matrix"})
        return None

    modifiers = []
    for value in query.get("modifiers") or []:
        mod_id = bank.resolve("evidence-modifiers", "modifiers", value, resolved)
        if mod_id not in matrix["modifiers"]:
            raise BankQueryError(
                "invalid",
                "modifiers",
                value,
                f"Matrix {matrix['id']} does not use modifier {mod_id}",
            )
        modifiers.append(bank.get("evidence-modifiers", mod_id))
    net = sum(1 if m.get("direction") == "up" else -1 for m in modifiers)
    effective = shift_evidence(start, net, matrix["maxNetShift"])
    if net != 0:
        reasons.append(
            {
                "code": "evidence_shift",
                "ref": matrix["id"],
                "params": {
                    "from": start,
                    "to": effective,
                    "net": str(net),
                    "maxNetShift": str(matrix["maxNetShift"]),
                },
            }
        )

    cell = next(
        (c for c in matrix["cells"] if c["claimType"] == claim_type and c["evidence"] == effective),
        None,
    )
    top = cell.get("max") if cell else None
    allowed: dict[str, Any] = {
        "claimType": claim_type,
        "evidence": {
            "start": start,
            "startFrom": start_from,
            "net": net,
            "effective": effective,
            "modifiers": [m["id"] for m in modifiers],
        },
        "matrix": matrix["id"],
        "licensed": top is not None,
        "allowedStrength": None,
        "caps": [],
        "requires": (cell or {}).get("requires") or [],
        "fallback": (cell or {}).get("fallback"),
    }
    if top is None:
        params: dict[str, Any] = {"claimType": claim_type, "evidence": effective}
        fallback = (cell or {}).get("fallback")
        if fallback:
            params |= {"fallbackClaimType": fallback["claimType"], "fallbackMax": fallback["max"]}
        reasons.append({"code": "claim_not_licensed", "ref": matrix["id"], "params": params})
        return allowed
    allowed["caps"].append({"kind": "matrix", "ref": matrix["id"], "strength": top})
    reasons.append(
        {
            "code": "matrix_cap",
            "ref": matrix["id"],
            "params": {"claimType": claim_type, "evidence": effective, "strength": top},
        }
    )
    for style_id in sorted(set(journal_styles) | ({style} if style else set())):
        entry = bank.get("styles", style_id)
        if entry is None or not meets_status(entry["status"], min_status):
            continue
        cap = next(
            (c.get("max") for c in entry.get("claimTypes") or [] if c["claimType"] == claim_type),
            None,
        )
        if not cap:
            continue
        allowed["caps"].append({"kind": "style", "ref": style_id, "strength": cap})
        reasons.append(
            {
                "code": "style_cap",
                "ref": style_id,
                "params": {"claimType": claim_type, "strength": cap},
            }
        )
    allowed["allowedStrength"] = weakest([c["strength"] for c in allowed["caps"]])
    return allowed


def with_rule_caps(
    allowed: dict[str, Any], rules: list[dict[str, Any]], reasons: list[dict[str, Any]]
) -> dict[str, Any]:
    """Adds the caps of rules already scoped to the step or section (``id``, ``maxStrength``)."""
    if not allowed["licensed"]:
        return allowed
    for rule in rules:
        if not rule.get("maxStrength"):
            continue
        allowed["caps"].append({"kind": "rule", "ref": rule["id"], "strength": rule["maxStrength"]})
        reasons.append(
            {"code": "rule_cap", "ref": rule["id"], "params": {"strength": rule["maxStrength"]}}
        )
    allowed["allowedStrength"] = weakest([c["strength"] for c in allowed["caps"]])
    return allowed
