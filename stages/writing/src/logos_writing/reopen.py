"""A scientific decision of the paper the researcher opens again, after it was taken.

In a light run the assistant takes each decision's recommended way, with its reason, and the
package shows it (``ResearchDecisions.md``). The researcher may take another way at the claims
lock or at sign-off: the answer names the decision, the way, and why. The way is kept beside
the run, the run goes back to the step that takes the decision, and that step takes the way the
researcher chose; every step after it that read what changed is done again. A way that is not
one the decision offered, a decision the run did not take, or a way without a reason is refused,
and the refusal is kept, so the record says what was asked and why it did not stand.
"""

from __future__ import annotations

import datetime as dt
from typing import Any

from logos_engine import RunContext

from logos_writing.feedback import Feedback

FILE = "reopened_decisions"
#: The step that takes each decision.
OWNER = {
    "D-scope": "data_report",
    "D-limits-place": "evaluate",
    "D-explain": "contracts",
    "D-limits": "contracts",
    "D-stance": "contracts",
    "D-conclusion": "draft_conclusion",
}
#: Set by the engine when it is built: where the run's gate answers are kept.
FEEDBACK: Feedback | None = None


def asked(params: dict[str, Any]) -> list[dict[str, Any]]:
    """The decisions a gate answer opens again: ``params["reopen"]``, a list of
    ``{"decision", "answer", "why"}``."""
    given = params.get("reopen") if isinstance(params, dict) else None
    return [g for g in given if isinstance(g, dict)] if isinstance(given, list) else []


def refusal(given: dict[str, Any], taken: dict[str, dict[str, Any]]) -> str | None:
    """Why a reopening cannot stand, None when it can."""
    stop = given.get("decision")
    decided = taken.get(stop)
    if decided is None:
        return f"the run took no decision {stop}"
    ways = [o["id"] for o in decided.get("options") or []]
    if given.get("answer") not in ways:
        return f"{stop} offers {', '.join(ways)}"
    if not str(given.get("why") or "").strip():
        return "say why the decision is taken another way"
    return None


def record(
    ctx: RunContext, feedback: Feedback, given: list[dict], taken: list[dict], by: str
) -> list[dict]:
    """Keeps each reopening with whether it stands; returns the ones that stand."""
    latest = {d["stop"]: d for d in taken}
    at = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
    kept = list(feedback.load(ctx, FILE) or [])
    standing = []
    for g in given:
        why_not = refusal(g, latest)
        entry = {
            "decision": g.get("decision"),
            "answer": g.get("answer"),
            "why": str(g.get("why") or "").strip(),
            "by": by,
            "at": at,
            "valid": why_not is None,
            **({"refused": why_not} if why_not else {}),
        }
        kept.append(entry)
        if why_not is None:
            standing.append(entry)
    feedback.save(ctx, FILE, kept)
    return standing


def chosen(ctx: RunContext, stop: str) -> dict[str, Any] | None:
    """The way the researcher last chose for a decision opened again, or None."""
    if FEEDBACK is None or not getattr(ctx, "run_id", None):
        return None
    found = [e for e in FEEDBACK.load(ctx, FILE) or [] if e.get("valid") and e["decision"] == stop]
    return found[-1] if found else None


def owner(stop: str) -> str | None:
    """The step that takes a decision: a check asked for a threat is the statements step's."""
    return "axis" if stop.startswith("D-check-") else OWNER.get(stop)


def earliest(standing: list[dict], order: list[str]) -> str | None:
    """The first step, in pipeline ``order``, that takes one of the decisions opened again."""
    steps = [s for e in standing if (s := owner(e["decision"])) is not None]
    return min(steps, key=order.index) if steps else None
