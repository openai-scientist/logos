"""The words of the writing gates (the lock, the sign-off and a checkpoint's ways): code writes each
line in English from these templates, and the gate shows it through the run's presenter (see
``words_vi`` for Vietnamese)."""

from __future__ import annotations

from typing import Any

LOCK_ASK = (
    "Lock the claims and freeze the graph? Once frozen, any sentence that says more than "
    "these claims is caught by the read-back and sent back."
)
LOCK_REFUSE = "To send it back, write a comment: the stage returns to the axis step with it."
CEILING = "The claim ceiling allows at most “{strength}”."
CLAIMS_HEAD = "Claims to lock:"
CLAIM_LINE = "- {sid} ({type}, {label}): at most “{strength}”"
TEXT_LINE = "  As the paper will state it: {text}"
UNWRITTEN_HEAD = "Not written in the paper:"
UNWRITTEN_LINE = "- {sid} ({type}) not written: {why}"
MORE = "and {n} more claims; read the claims file for all of them."
#: The most claims the lock prompt lists; the claims file holds all of them.
SHOWN = 12

SIGN_ASK = (
    "Sign the manuscript? It becomes submission-ready only when nothing else is open; "
    "it is never submitted for you."
)
STILL_OPEN = "Still open besides your signature:"
DECIDE_ISSUES = (
    "Decide each open major review issue (params.issues: {id: {decision, reason}}), even to "
    "leave it open; the paper is not signed while one is undecided:"
)
EDITOR = "The editor raised, not verified (confirm or dismiss in a comment):"
BY_POLICY = "Approved by the light-mode policy, not by you:"
POLICY_LINE = (
    "{name} was approved by the light-mode policy, not by you: every hard rule of it passes. "
    "To decide it yourself, run this step again; it will ask you."
)
#: A checkpoint's way as an option shows its rules: the count of hard rules failing, the rest in
#: the reason.
HARD_FAILING = "{n} hard rules failing"
#: Said at a plan checkpoint whose built way fails a hard rule: what each answer does.
KEEP_FAILING = (
    "Keeping it approves it as your decision, with the failing hard rules recorded on its "
    "scorecard and in the ledger; the draft is then written from it. Building it again, or a "
    "note, approves nothing."
)


READINESS_HEAD = "What the package still lacks for a paper:"
READINESS_LINE = "- {need}: {reason}"


def lock_prompt(labels: dict[str, Any], lacks: list[tuple[str, str]] | None = None) -> str:
    """The lock gate's question: what freezing does, how to send it back, the claim ceiling and
    the claims with the most each may say, so the researcher reads them without opening a file.
    ``lacks``: what the experiment package still lacks for a paper, each a need and its reason."""
    rows = labels.get("labels", [])
    lines = [LOCK_ASK, LOCK_REFUSE]
    if lacks:
        lines.append(READINESS_HEAD)
        lines += [READINESS_LINE.format(need=need, reason=reason) for need, reason in lacks]
    ceiling = (labels.get("ceiling") or {}).get("strength")
    if ceiling:
        lines.append(CEILING.format(strength=ceiling))
    if rows:
        lines.append(CLAIMS_HEAD)
    for r in rows[:SHOWN]:
        lines.append(
            CLAIM_LINE.format(
                sid=r["statement_id"], type=r["type"], label=r["label"], strength=r["strength"]
            )
        )
        if r.get("approved_text"):
            lines.append(TEXT_LINE.format(text=r["approved_text"]))
    if len(rows) > SHOWN:
        lines.append(MORE.format(n=len(rows) - SHOWN))
    dropped = labels.get("not_written", [])
    if dropped:
        lines.append(UNWRITTEN_HEAD)
        lines += [
            UNWRITTEN_LINE.format(sid=d["statement_id"], type=d["type"], why=d["why"])
            for d in dropped[:SHOWN]
        ]
    if len(dropped) > SHOWN:
        lines.append(MORE.format(n=len(dropped) - SHOWN))
    return "\n".join(lines)
