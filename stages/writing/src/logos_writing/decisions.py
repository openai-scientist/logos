"""What the researcher decides on each review issue at sign-off, and what the decision may do.

What a researcher may decide follows what the issue is, never which check raised it: a fault
code verified (a wrong value, a broken mark, a paper that says otherwise than the record) closes
only when the check runs again and passes; a scientific issue closes when an adjudicator finds
the researcher's quoted evidence answers it, or when the researcher overrides it on the record;
anything else the researcher may dismiss, with a reason. Every decision is kept, refused ones
too, so the response letter, the open issues and the approval ledger say who decided what.
"""

from __future__ import annotations

import datetime as dt
from typing import Any

from logos_engine import RunContext

from logos_writing.feedback import Feedback

FILE = "issue_decisions"
#: What each kind of issue lets the researcher choose. "open" leaves it open: a decision too,
#: and the issue still blocks the paper.
CHOICES: dict[str, tuple[str, ...]] = {
    "correctness": ("accept", "open", "contest"),
    "scientific": ("accept", "open", "contest", "override"),
    "other": ("accept", "open", "dismiss"),
}
SERIOUS = ("critical", "blocking", "major")


def entries(feedback: Feedback, ctx: RunContext) -> list[dict]:
    return feedback.load(ctx, FILE) or []


def latest(found: list[dict]) -> dict[str, dict]:
    """The last valid decision on each issue."""
    out: dict[str, dict] = {}
    for e in found:
        if e.get("valid"):
            out[e["issue_id"]] = e
    return out


def refusal(decision: dict, issue: dict | None) -> str | None:
    """Why a decision cannot stand, None when it can."""
    if issue is None:
        return "no such issue"
    kind = issue.get("decision_class", "other")
    choice = decision.get("decision")
    if choice not in CHOICES.get(kind, ()):
        return f"a {kind} issue takes {', '.join(CHOICES.get(kind, ()))} or stays open"
    if choice in ("dismiss", "override") and not str(decision.get("reason", "")).strip():
        return f"{choice} needs a reason"
    if (
        choice == "contest"
        and kind == "scientific"
        and not (
            str(decision.get("reason", "")).strip()
            and str(decision.get("evidence_ref", "")).strip()
            and str(decision.get("support_span", "")).strip()
        )
    ):
        return "contesting a scientific issue needs a reason, an evidence ref and its words"
    return None


def record(
    feedback: Feedback,
    ctx: RunContext,
    given: dict[str, Any],
    issues: list[dict],
    by: str,
) -> list[dict]:
    """Keeps the researcher's decisions, each with whether it stands; returns the new entries."""
    by_id = {i["comment_id"]: i for i in issues}
    at = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
    new = []
    for issue_id, decision in given.items():
        decision = decision if isinstance(decision, dict) else {"decision": decision}
        issue = by_id.get(issue_id)
        why = refusal(decision, issue)
        new.append(
            {
                "issue_id": issue_id,
                "decision": decision.get("decision"),
                "reason": decision.get("reason", ""),
                "evidence_ref": decision.get("evidence_ref", ""),
                "support_span": decision.get("support_span", ""),
                "decision_class": (issue or {}).get("decision_class"),
                "by": by,
                "at": at,
                "valid": why is None,
                **({"refused": why} if why else {}),
            }
        )
    feedback.save(ctx, FILE, entries(feedback, ctx) + new)
    return new


def apply(issues: list[dict], found: list[dict]) -> list[dict]:
    """The issues with the researcher's decisions on them: dismissed and overridden ones leave
    the blockers, kept on record; a contested fault stays open for whoever owns its source; a
    contested scientific issue closes only on an adjudicator's "refutes"."""
    decided = latest(found)
    out = []
    for i in issues:
        d = decided.get(i.get("comment_id"))
        if d is None:
            out.append(i)
            continue
        i = {**i, "researcher_decision": d["decision"], "notes": [*i.get("notes", [])]}
        if d["decision"] == "dismiss":
            i["settled"] = True
            i["notes"].append(f"dismissed by {d['by']}: {d['reason']}")
        elif d["decision"] == "override":
            i["settled"] = True
            ruling = d.get("ruling", "not adjudicated")
            i["notes"].append(f"overridden by {d['by']}: {d['reason']} (adjudicator: {ruling})")
        elif d["decision"] == "contest":
            if i.get("decision_class") == "correctness":
                owner = "the record's owner" if i.get("route") == "author" else "the developers"
                i["notes"].append(f"contested by {d['by']}: {d['reason']}; for {owner}")
            elif d.get("ruling") == "refutes":
                i["settled"] = True
                i["notes"].append(
                    f"contested by {d['by']} with {d['evidence_ref']}; the adjudicator found it "
                    "refutes the issue"
                )
            else:
                i["notes"].append(
                    f"contested by {d['by']}; adjudicator: {d.get('ruling', 'pending')}"
                )
        out.append(i)
    return out


def undecided(issues: list[dict], found: list[dict]) -> list[dict]:
    """The open major and critical issues the researcher has not decided: the paper is not
    signed while any is left."""
    decided = latest(found)
    return [
        i
        for i in issues
        if not i.get("settled")
        and i.get("severity") in SERIOUS
        and i.get("comment_id") not in decided
    ]
