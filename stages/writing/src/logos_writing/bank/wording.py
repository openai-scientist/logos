"""The wording the bank gives one step: the rules that apply there and where each comes from, the
overclaims made at the step, and the phrase frames capped at the claim's allowed strength
(``src/core/query/wording.ts`` ``computeWording``; ``blueprint.ts`` ``pickFrames``). Logos spec 11,
WB-601, WB-611a.

Only the parts logos recomputes per paper are ported: no section-only query, stance, function or
argument-element filter. Reasons keep the bank's codes, refs, params and order.
"""

from __future__ import annotations

from typing import Any

from logos_writing.bank.data import Bank, BankQueryError, meets_status, strength_rank, weakest
from logos_writing.bank.strength import allowed_from_matrix, with_rule_caps

#: Frames the blueprint keeps per step (``blueprint.ts`` ``FRAMES_PER_STEP``).
FRAMES_PER_STEP = 3
#: A venue requirement's force as a rule level (``schemas/style.ts`` ``RULE_LEVEL_OF_FORCE``).
RULE_LEVEL_OF_FORCE = {"required": "must", "recommended": "should", "forbidden": "avoid"}


def _by_id(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(items, key=lambda item: item["id"])


def step_of(bank: Bank, step_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """The move and the step a step id (or its alias) names."""
    wanted = bank.aliases.get(step_id, step_id)
    for move in bank.entries("moves"):
        for step in move.get("steps") or []:
            if step["id"] == wanted:
                return move, step
    raise BankQueryError("unknown_id", "step", step_id, f"Unknown step: {step_id}")


def declaration_purposes(bank: Bank) -> dict[str, str]:
    """What each declaration of the back matter states, by the declaration type its step lists:
    the words an author is asked in when the declaration is theirs alone to give."""
    out: dict[str, str] = {}
    for move in bank.entries("moves"):
        for step in move.get("steps") or []:
            for kind in step.get("declarationTypes") or []:
                if step.get("purpose"):
                    out.setdefault(kind, step["purpose"])
    return out


def home_steps(bank: Bank, claim_type: str) -> set[str]:
    """The steps whose ``claimTypes`` list the claim type (``derived.ts`` ``homeStepsOf``)."""
    return {
        step["id"]
        for move in bank.entries("moves")
        for step in move.get("steps") or []
        if claim_type in (step.get("claimTypes") or [])
    }


def favoured_styles(journal: dict[str, Any] | None) -> list[dict[str, Any]]:
    return [s for s in (journal or {}).get("styles") or [] if s.get("force") != "excluded"]


def excluded_styles(journal: dict[str, Any] | None) -> list[str]:
    return [s["style"] for s in (journal or {}).get("styles") or [] if s.get("force") == "excluded"]


def _targets(rule: dict[str, Any], kind: str) -> list[str]:
    out = []
    for item in rule.get("constraints") or []:
        target = item.get("step") or item.get("set")
        if item.get("kind") == kind and target:
            out.append(target)
    return out


def compute_wording(
    bank: Bank, query: dict[str, Any], *, min_status: str = "draft"
) -> dict[str, Any]:
    """``query``: ``step`` (required here), optional ``journal`` and ``strength``, and a claim
    (``claimType`` with ``evidenceLevel`` or ``evidenceType``, optional ``modifiers`` and
    ``style``)."""
    resolved: list[dict[str, Any]] = []
    reasons: list[dict[str, Any]] = []
    move, step = step_of(bank, query["step"])
    section, step_id = move["section"], step["id"]
    strength = (
        bank.resolve("strength-levels", "strength", query["strength"], resolved)
        if query.get("strength") is not None
        else None
    )
    journal_id = (
        bank.resolve("journals", "journal", query["journal"], resolved)
        if query.get("journal")
        else None
    )
    journal = bank.get("journals", journal_id) if journal_id else None
    evidence = query.get("evidenceLevel") is not None or query.get("evidenceType") is not None
    if query.get("claimType") is not None and not evidence:
        raise BankQueryError(
            "invalid",
            "evidenceLevel",
            "",
            "A claim type needs an evidence level or an evidence type to compute the allowed "
            "strength",
        )
    if query.get("claimType") is None and (
        evidence or query.get("modifiers") or query.get("style")
    ):
        raise BankQueryError(
            "invalid",
            "claimType",
            "",
            "Evidence, modifiers or a style need a claim type to compute the allowed strength",
        )
    claimed = query.get("claimType") is not None

    hidden = 0

    def visible(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
        nonlocal hidden
        kept = [i for i in items if meets_status(i["status"], min_status)]
        hidden += len(items) - len(kept)
        return kept

    scoped = [f for f in bank.entries("phrase-frames") if step_id in (f.get("steps") or [])]
    if not scoped:
        reasons.append({"code": "no_frames_for_step", "ref": step_id})
    frames = visible(scoped)
    # Words with an example in the section count only toward what the status filter hides.
    visible(
        [
            w
            for w in bank.entries("vocabulary")
            if any(e.get("section") == section for e in w.get("examples") or [])
        ]
    )

    def applies(rule: dict[str, Any]) -> bool:
        steps = rule.get("steps") or []
        sections = rule.get("sections") or []
        return step_id in steps or (not steps and (section in sections or "any" in sections))

    sources: dict[str, list[dict[str, Any]]] = {}
    for rule in bank.entries("rules"):
        if applies(rule):
            sources.setdefault(rule["id"], []).append({"kind": "step", "ref": step_id})
    kept: set[str] = set()
    ruled_out = excluded_styles(journal)
    for favoured in sorted(favoured_styles(journal), key=lambda s: s["style"]):
        style = bank.get("styles", favoured["style"])
        if (
            style is None
            or style["id"] in ruled_out
            or not meets_status(style["status"], min_status)
        ):
            continue
        added = 0
        for use in style.get("rules") or []:
            rule = bank.get("rules", use["rule"])
            if rule is None or not applies(rule):
                continue
            sources.setdefault(rule["id"], []).append(
                {"kind": "style", "ref": style["id"], "level": use["level"]}
            )
            kept.add(rule["id"])
            added += 1
        if added:
            reasons.append(
                {
                    "code": "journal_favours_style",
                    "ref": style["id"],
                    "params": {"journal": journal["id"], "rules": str(added)},
                }
            )
    for use in [r for r in (journal or {}).get("requirements") or [] if r.get("kind") == "rule"]:
        rule = bank.get("rules", use.get("ref", ""))
        if rule is None or not applies(rule):
            continue
        sources.setdefault(rule["id"], []).append(
            {"kind": "journal", "ref": journal["id"], "level": RULE_LEVEL_OF_FORCE[use["force"]]}
        )
        kept.add(rule["id"])
    for excluded_id in sorted(ruled_out):
        style = bank.get("styles", excluded_id)
        if style is None:
            continue
        removed = sorted(
            r["rule"]
            for r in style.get("rules") or []
            if r["rule"] in sources and r["rule"] not in kept
        )
        for rule_id in removed:
            sources.pop(rule_id, None)
        reasons.append(
            {
                "code": "journal_excludes_style",
                "ref": style["id"],
                "params": {"journal": journal["id"], "removed": str(len(removed))},
            }
        )
    rule_entries = _by_id(visible([r for r in bank.entries("rules") if r["id"] in sources]))
    rules = [
        {
            "id": r["id"],
            "name": r["name"],
            "kind": r["kind"],
            "statement": r["statement"],
            "maxStrength": (r.get("spec") or {}).get("maxStrength"),
            "preferSets": sorted(_targets(r, "prefer_set")),
            "avoidSets": sorted(_targets(r, "avoid_set")),
            "from": sources[r["id"]],
            "status": r["status"],
            "verification": r.get("verification"),
            "steps": r.get("steps") or [],
        }
        for r in rule_entries
    ]
    if strength:
        for rule in rules:
            if rule["maxStrength"] and strength_rank(rule["maxStrength"]) < strength_rank(strength):
                reasons.append(
                    {
                        "code": "rule_caps_strength",
                        "ref": rule["id"],
                        "params": {"strength": rule["maxStrength"]},
                    }
                )

    allowed = None
    if claimed:
        journal_styles = [
            s["style"] for s in favoured_styles(journal) if s["style"] not in ruled_out
        ]
        allowed = allowed_from_matrix(
            bank,
            query,
            discipline=(journal or {}).get("discipline") or "general",
            journal_styles=journal_styles,
            reasons=reasons,
            resolved=resolved,
            min_status=min_status,
        )
        if allowed is not None:
            allowed = with_rule_caps(allowed, rules, reasons)
    if allowed is not None and not allowed["licensed"]:
        before = len(frames)
        frames = [f for f in frames if not f.get("strength")]
        reason = next((r for r in reasons if r["code"] == "claim_not_licensed"), None)
        if reason is not None:
            reason["params"] = {**reason.get("params", {}), "removed": str(before - len(frames))}
    frame_cap = weakest([s for s in (strength, (allowed or {}).get("allowedStrength")) if s])
    if frame_cap:
        before = len(frames)
        frames = [
            f
            for f in frames
            if not f.get("strength") or strength_rank(f["strength"]) <= strength_rank(frame_cap)
        ]
        if before > len(frames):
            params = {"strength": frame_cap, "removed": str(before - len(frames))}
            if (allowed or {}).get("allowedStrength"):
                params["allowed"] = allowed["allowedStrength"]
            reasons.append({"code": "strength_cap", "params": params})
    unrated = sum(1 for f in frames if not f.get("strength"))
    if unrated and (frame_cap or allowed is not None):
        reasons.append({"code": "strength_unknown", "params": {"count": str(unrated)}})

    def sets_from(field: str) -> list[dict[str, Any]]:
        via: dict[str, list[str]] = {}
        for rule in rules:
            for set_id in rule[field]:
                via.setdefault(set_id, []).append(rule["id"])
        return _by_id(visible([s for s in bank.entries("lexical-sets") if s["id"] in via]))

    prefer, avoid = sets_from("preferSets"), sets_from("avoidSets")
    avoided = {s["id"] for s in avoid}
    for item in prefer:
        if item["id"] in avoided:
            reasons.append({"code": "set_preferred_and_avoided", "ref": item["id"]})

    overclaims = _by_id(
        visible(
            [o for o in bank.entries("overclaims") if step_id in home_steps(bank, o["claimType"])]
        )
    )
    if hidden:
        reasons.append(
            {"code": "below_min_status", "params": {"minStatus": min_status, "hidden": str(hidden)}}
        )
    return {
        "section": section,
        "step": step_id,
        "strength": strength,
        "allowed": allowed,
        "frameCap": frame_cap,
        "frames": _by_id(frames),
        "rules": rules,
        "preferSets": prefer,
        "avoidSets": avoid,
        "overclaims": overclaims,
        "reasons": reasons,
    }


def pick_frames(frames: list[dict[str, Any]], cap: str | None) -> list[dict[str, Any]]:
    """The frames the blueprint keeps: rated ones (strongest first under a cap), then unrated."""
    rated = [f for f in frames if f.get("strength")]
    unrated = _by_id([f for f in frames if not f.get("strength")])
    ordered = (
        sorted(rated, key=lambda f: (-strength_rank(f["strength"]), f["id"]))
        if cap
        else _by_id(rated)
    )
    return (ordered + unrated)[:FRAMES_PER_STEP]
