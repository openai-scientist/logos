"""What the bank tells a section writer, each rule once at its own reach and by its status (logos
spec 11, WB-303, WB-501 step 5, WB-611 to WB-618, WB-621).

* Reach (WB-611a): a rule tied to the step goes to that step; a rule of the section tied to no step
  goes once to the section; a rule of the whole paper (``sections: any``), and one a style or the
  venue brings, goes once to the paper's writing contract. The bank's ``from`` names the step for
  every rule found at it, so the reach is read from the rule itself.
* Status (WB-613): an approved rule is a rule; a draft whose source was checked is a suggestion;
  an unverified draft is left out (Q-B10).
* Order (WB-611b): rules a logos check enforces, then approved rules, then drafts by level and id.
  None is cut.
* Conflicts (WB-615): both rules are kept, with which wins when only one can be followed.
* Frames (WB-303): a step's frames are capped at the strength its claims may take there, after the
  step's rule caps (WB-501 step 5).
"""

from __future__ import annotations

from typing import Any, Literal

from logos_writing.bank.checkmap import enforced_by
from logos_writing.bank.claims import LOGOS_OF, BankClaim, lower
from logos_writing.bank.data import Bank, meets_status
from logos_writing.bank.mapping import steps_of
from logos_writing.bank.strength import with_rule_caps
from logos_writing.bank.wording import compute_wording, pick_frames, step_of

Use = Literal["rule", "suggestion"]
Reach = Literal["step", "section", "paper"]
#: The logos scale as the bank's (Q-B2).
BANK_OF = {"none": "str.s0", "suggest": "str.s1", "indicate": "str.s2", "show": "str.s3"}
#: The order drafts take within a reach (WB-611b): sentence, word, paragraph, then the wider ones.
LEVEL_ORDER = ("sentence", "word", "paragraph", "section", "paper")
#: Logos sections the model writes that are a bank section of the same name: they take that
#: section's rules once. Limitations is the bank's Discussion move that bounds the claims
#: (Q-B1): it takes that move's step rules, never the rules of the whole Discussion.
OWN_SECTION = ("introduction", "related_work", "results", "discussion", "conclusion")


#: What a writer is told of a bank entry approved while its source was not checked: it is used,
#: and argued on the paper's own reasoning, never cited as an authority.
UNCHECKED_SOURCE = (
    "approved, but its source is not checked: follow it on the paper's own reasoning, and never "
    "cite the bank or this entry's source as the authority for it"
)


def unchecked_source(entry: dict[str, Any]) -> bool:
    """An entry the bank approved whose source no one checked."""
    return entry.get("status") == "approved" and entry.get("verification") in (None, "unverified")


def use_of(rule: dict[str, Any]) -> Use | None:
    """How a rule is used, by its status (WB-613)."""
    if not meets_status(rule.get("status", "draft")):
        return None
    if rule.get("status") == "approved":
        return "rule"
    if rule.get("verification") in (None, "unverified"):
        return None
    return "suggestion"


def reach_of(bank: Bank, rule: dict[str, Any], step_id: str, section: str) -> Reach:
    """Where a rule found at a step goes (WB-611a), read from the rule itself: the wording result
    carries the rule's steps, not its sections."""
    full = {**(bank.get("rules", rule["id"]) or {}), **rule}
    by_step = any(f.get("kind") == "step" for f in rule.get("from") or [])
    if by_step and step_id in (full.get("steps") or []):
        return "step"
    if by_step and not full.get("steps") and section in (full.get("sections") or []):
        return "section"
    return "paper"


def _order(rule: dict[str, Any]) -> tuple:
    level = rule.get("level") or "paper"
    return (
        0 if rule["id"] in enforced_by() else 1 if rule.get("status") == "approved" else 2,
        LEVEL_ORDER.index(level) if level in LEVEL_ORDER else len(LEVEL_ORDER),
        rule["id"],
    )


def _entry(bank: Bank, rule: dict[str, Any]) -> dict[str, Any]:
    full = bank.get("rules", rule["id"]) or {}
    out: dict[str, Any] = {
        "id": rule["id"],
        "statement": rule["statement"],
        "use": use_of({**full, **rule}),
        "level": full.get("level"),
    }
    if out["use"] == "rule" and unchecked_source({**full, **rule}):
        out["source"] = UNCHECKED_SOURCE
    checks = enforced_by().get(rule["id"])
    if checks:
        # Logos's own check decides, in its own words and at its own level (WB-617).
        out["enforced_by_logos"] = checks
    # WB-616: a scope note of another discipline would drop the example; the bank has none yet
    # (WB-912), so every example is shown.
    if full.get("example"):
        out["example"] = full["example"]
    return out


def ordered(bank: Bank, rules: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The rules a prompt takes, in order, each once, with how it is used."""
    seen: dict[str, dict[str, Any]] = {}
    for r in rules:
        full = {**(bank.get("rules", r["id"]) or {}), **r}
        if r["id"] not in seen and use_of(full):
            seen[r["id"]] = full
    return [_entry(bank, r) for r in sorted(seen.values(), key=_order)]


def conflicts(bank: Bank, rules: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The pairs of rules that pull apart (``conflictsWith``) among the ones given, both kept, with
    the one that wins when only one can be followed (WB-615): a rule a logos check enforces, then
    an approved rule over a draft; two drafts have no winner and go to the reviewer."""
    ids = {r["id"] for r in rules}
    out = []
    pairs: set[frozenset[str]] = set()
    for a in sorted(ids):
        for b in sorted((bank.get("rules", a) or {}).get("conflictsWith") or []):
            if b not in ids or frozenset((a, b)) in pairs:
                continue
            pairs.add(frozenset((a, b)))
            x, y = sorted((a, b))
            ra, rb = bank.get("rules", x) or {}, bank.get("rules", y) or {}
            ea, eb = x in enforced_by(), y in enforced_by()
            if ea != eb:
                wins, why = (x if ea else y), "a logos check enforces it"
            elif (ra.get("status") == "approved") != (rb.get("status") == "approved"):
                wins = x if ra.get("status") == "approved" else y
                why = "it is approved and the other is a draft"
            else:
                wins, why = None, "neither is enforced by logos or approved: the reviewer decides"
            note = ra.get("conflictNote") or rb.get("conflictNote")
            out.append(
                {"rules": [x, y], "wins": wins, "why": why, **({"note": note} if note else {})}
            )
    return out


def step_cap(bank: Bank, step_rules: list[dict[str, Any]], claims: list[BankClaim]) -> str | None:
    """The strength the claims a step carries may take there: each claim's own level after the
    step's rule caps (WB-501 step 5), lowered to logos's level (WB-502); the weakest wins. None
    when the step carries no claim."""
    levels = []
    for claim in claims:
        level = claim.final_strength
        if claim.allowed is not None and claim.allowed.get("licensed"):
            capped = with_rule_caps(
                {**claim.allowed, "caps": list(claim.allowed["caps"])}, step_rules, []
            )
            level = lower(LOGOS_OF[capped["allowedStrength"]], level)
        levels.append(level)
    if not levels:
        return None
    return min(levels, key=("none", "suggest", "indicate", "show").index)


#: The techniques a step's writer is given, at most: the most specific first.
STEP_TECHNIQUES = 4


def step_techniques(bank: Bank, step_id: str) -> list[dict[str, Any]]:
    """The bank's techniques for one step: what each is, how to apply it, and whether it is a rule
    (approved) or a suggestion (any other status). A technique tied to fewer steps is more
    specific to this one and comes first."""
    found = [
        t
        for t in bank.entries("techniques")
        if step_id in (t.get("steps") or []) and t.get("status") != "deprecated"
    ]
    found.sort(key=lambda t: (len(t.get("steps") or []), t.get("id", "")))
    return [
        {
            "id": t["id"],
            "use": "rule" if t.get("status") == "approved" else "suggestion",
            "name": t.get("name"),
            "principle": t.get("principle"),
            "how": t.get("howToApply"),
            **({"source": UNCHECKED_SOURCE} if unchecked_source(t) else {}),
        }
        for t in found[:STEP_TECHNIQUES]
    ]


def section_guidance(
    bank: Bank,
    journal_id: str,
    blueprint: dict[str, Any],
    section_id: str,
    moves: list[str],
    claims_by_paragraph: dict[str, tuple[list[str], list[BankClaim]]],
    paper: list[str] | None = None,
) -> dict[str, Any]:
    """What one section's writer is given: the section's rules once, and for each move the steps it
    draws on with their own rules, overclaims and frames. ``claims_by_paragraph``: each paragraph's
    moves and the rated claims it carries; a step's frames are capped for each paragraph at the
    level of its own claims (WB-303), never at another paragraph's. Paper rules are left to
    ``paper_rules``; ``paper`` names them, so a conflict between one of them and a rule here is
    told here. Every rule found is returned in ``all_rules`` for the reviewer."""
    section_rules: list[dict[str, Any]] = []
    found: list[dict[str, Any]] = []
    out_moves = []

    def framed(wording: dict[str, Any]) -> list[dict[str, Any]]:
        return [
            {"id": f["id"], "frame": f["frame"], "strength": f.get("strength")}
            for f in pick_frames(wording["frames"], wording["frameCap"])
        ]

    for move in dict.fromkeys(moves):
        steps = []
        for step_id in steps_of(section_id, move, blueprint):
            bank_move, step = step_of(bank, step_id)
            wording = compute_wording(bank, {"step": step_id, "journal": journal_id})
            here = [
                r
                for r in wording["rules"]
                if reach_of(bank, r, step_id, bank_move["section"]) == "step"
            ]
            if section_id in OWN_SECTION and bank_move["section"] == section_id:
                section_rules += [
                    r
                    for r in wording["rules"]
                    if reach_of(bank, r, step_id, bank_move["section"]) == "section"
                ]
            found += wording["rules"]
            capped = []
            for pid, (own_moves, claims) in claims_by_paragraph.items():
                cap = step_cap(bank, wording["rules"], claims) if move in own_moves else None
                if cap is None:
                    continue
                at = compute_wording(
                    bank, {"step": step_id, "journal": journal_id, "strength": BANK_OF[cap]}
                )
                capped.append({"paragraph_id": pid, "strength": cap, "frames": framed(at)})
            steps.append(
                {
                    "step": step_id,
                    "name": step.get("name"),
                    "purpose": step.get("purpose"),
                    # Frames for a paragraph that carries no rated claim; a paragraph that
                    # does takes its own, at its claims' level.
                    "frames": framed(wording),
                    **({"paragraphs": capped} if capped else {}),
                    "rules": ordered(bank, here),
                    # How a writer at this step does it well, as the bank's techniques say: each
                    # read as a suggestion while it is a draft.
                    "techniques": step_techniques(bank, step_id),
                    "overclaims": [
                        {
                            "id": o["id"],
                            "use": "rule" if o.get("status") == "approved" else "suggestion",
                            "problem": o["overclaim"],
                            "rewrite": o["rewrite"],
                        }
                        for o in wording["overclaims"]
                        if o.get("status") == "approved"
                        or o.get("verification") not in (None, "unverified")
                    ],
                }
            )
        out_moves.append({"move": move, "steps": steps})
    in_section = ordered(bank, section_rules)
    step_ids = {r["id"] for m in out_moves for s in m["steps"] for r in s["rules"]}
    reach = [r for r in found if r["id"] in step_ids or r["id"] in {x["id"] for x in in_section}]
    return {
        "section_rules": in_section,
        "moves": out_moves,
        # A pair met at a sentence of this section, across reaches; two paper rules are told once
        # with the paper's rules.
        "conflicts": [
            c
            for c in conflicts(bank, reach + [{"id": r} for r in paper or []])
            if not set(c["rules"]) <= set(paper or [])
        ],
        "all_rules": sorted({r["id"] for r in found}),
    }


def paper_rules(bank: Bank, journal_id: str, blueprint: dict[str, Any]) -> list[dict[str, Any]]:
    """The rules of the whole paper, once, for the writing contract (WB-611a): every rule found at a
    step of the venue's outline whose reach is the paper."""
    found = []
    for section in blueprint.get("sections") or []:
        for st in section.get("steps") or []:
            bank_move, _ = step_of(bank, st["id"])
            wording = compute_wording(bank, {"step": st["id"], "journal": journal_id})
            found += [
                r
                for r in wording["rules"]
                if reach_of(bank, r, st["id"], bank_move["section"]) == "paper"
            ]
    return ordered(bank, found)
