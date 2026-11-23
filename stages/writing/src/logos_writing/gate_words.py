"""The words of the lock gate: code writes each line in English from these templates, and the gate
shows it through the run's presenter."""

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


def lock_prompt(labels: dict[str, Any]) -> str:
    """The lock gate's question: what freezing does, how to send it back, the claim ceiling and
    the claims with the most each may say, so the researcher reads them without opening a file."""
    rows = labels.get("labels", [])
    lines = [LOCK_ASK, LOCK_REFUSE]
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
