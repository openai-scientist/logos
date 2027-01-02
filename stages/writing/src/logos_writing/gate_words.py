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
#: What the lock gate says in place of ``LOCK_REFUSE`` once the claims have no send-back left.
LOCK_NO_SEND_BACK = (
    "No send-back to the claims is left. A comment now does not change the claims: it is kept as "
    "an open finding of yours, listed here and at the sign-off. Approve to lock the claims as they "
    "stand."
)
#: The heading of the findings a researcher gave at the lock when no send-back was left.
OPEN_AT_LOCK = "Your findings at the claims lock that no send-back was left for:"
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
#: The final check may refuse a revised paragraph: the researcher hears that the change they
#: asked for is not in the paper, and why.
PUT_BACK = (
    "Paragraphs the final check put back to their earlier words, so a change asked for there is "
    "not in the paper:"
)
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


#: The gaps a source the paper read already answers, which the lock sends back to be worded again.
ANSWERED_HEAD = (
    "Gaps a source you reviewed already answers (a citation must say what its source says), sent "
    "back to be worded again:"
)
ANSWERED_LINE = "- {sid}: {source} reports “{sentence}”"
INCONSISTENT_HEAD = "Where the claims to lock disagree with the record:"
#: The threats to validity of the design as two readers read them, shown at the lock so the
#: researcher sees what the paper states, sets aside or leaves to check, and may change a reading.
THREATS_HEAD = (
    "Threats to validity of the study's design, as two readers read them against the record (to "
    "change a reading, write a comment with your reason):"
)
THREAT_LINE = "- {name}: {reading} ({ground}); {checked}; {place}"
#: Beside a threat the bank approved whose source no one checked.
SOURCE_UNCHECKED = " (approved in the bank; its source is not checked)"


def _unchecked(t: dict[str, Any]) -> bool:
    return t.get("status") == "approved" and t.get("verification") in (None, "unverified")


#: The hard rules of the argument plan that fail: approving does not lock a plan that breaks
#: one; with a send-back left, the plan goes back to the statements with them.
#: What the researcher decided at an earlier lock that the plan could not take, each with why.
REFUSED_HEAD = (
    "Your decisions the plan did not take, so the claims below stand as they were (decide them "
    "again in words that meet the reason):"
)
PLAN_FAILS_HEAD = (
    "Hard rules of the argument plan that fail (approving does not lock the plan while one fails; "
    "it goes back to the statements with them):"
)
#: The scientific decisions taken so far, which the researcher may take another way.
REOPEN_HEAD = (
    "Scientific decisions taken so far (to take one another way, answer with reopen: the "
    "decision, the way and why; the paper is written again from the step that takes it):"
)
REOPEN_LINE = "- {stop}: {question} Taken by {who}: {label}. Ways: {ways}"


def reopen_lines(taken: list[dict]) -> str:
    """The decisions taken so far, each with its ways, for a gate's prompt."""
    if not taken:
        return ""
    lines = [
        REOPEN_LINE.format(
            stop=d["stop"],
            question=d["question"],
            who="you" if d.get("by") == "researcher" else "the assistant",
            label=next((o["label"] for o in d["options"] if o["id"] == d["answer"]), d["answer"]),
            ways=", ".join(o["id"] for o in d["options"]),
        )
        for d in taken
    ]
    return f"\n{REOPEN_HEAD}\n" + "\n".join(lines)


#: The limits weighed as changing no claim, which the supplementary table lists.
ASIDE_HEAD = (
    "Limitations weighed as changing no claim, listed with why in the supplementary table "
    "rather than discussed (to keep one in the Limitations, write a comment):"
)
ASIDE_LINE = "- {sid}: {why}"
READING_WORDS = {
    "yes": "applies",
    "no": "does not apply",
    "unclear": "the record does not say whether it applies",
}
CHECKED_FULL = "a check of the record tests it"
CHECKED_PART = "checks of the record test it in part"
CHECKED_NONE = "no check of the record tests it"
PLACE_LIMIT = "the paper states it as a limitation"
PLACE_ASIDE = "set aside"
PLACE_LIST = "listed among the open issues for you to check"


def threat_line(t: dict[str, Any]) -> str:
    """One threat of the table as the lock shows it."""
    checks = f" ({', '.join(t['checks'])})" if t.get("checks") else ""
    checked = {
        "full": CHECKED_FULL + checks,
        "partial": CHECKED_PART + checks,
    }.get(t.get("coverage"), CHECKED_NONE)
    if t["applies"] == "yes":
        place = PLACE_ASIDE if t.get("coverage") == "full" else PLACE_LIMIT
    else:
        place = PLACE_ASIDE if t["applies"] == "no" else PLACE_LIST
    return THREAT_LINE.format(
        name=t["name"] + (SOURCE_UNCHECKED if _unchecked(t) else ""),
        reading=READING_WORDS.get(t["applies"], t["applies"]),
        ground=t.get("ground") or t.get("why") or "no ground in the record",
        checked=checked,
        place=place,
    )


READINESS_HEAD = "What the package still lacks for a paper:"
READINESS_LINE = "- {need}: {reason}"


def lock_prompt(labels: dict[str, Any], lacks: list[tuple[str, str]] | None = None) -> str:
    """The lock gate's question: what freezing does, how to send it back, the claim ceiling and
    the claims with the most each may say, so the researcher reads them without opening a file.
    ``lacks``: what the experiment package still lacks for a paper, each a need and its reason."""
    rows = labels.get("labels", [])
    lines = [LOCK_ASK, LOCK_REFUSE]
    refused = labels.get("refused", [])
    if refused:
        lines.append(REFUSED_HEAD)
        lines += [f"- {x}" for x in refused]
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
    answered = labels.get("answered_gaps", [])
    if answered:
        lines.append(ANSWERED_HEAD)
        lines += [
            ANSWERED_LINE.format(sid=a["statement_id"], source=a["source"], sentence=a["sentence"])
            for a in answered
        ]
    inconsistent = labels.get("inconsistent", [])
    if inconsistent:
        lines.append(INCONSISTENT_HEAD)
        lines += [f"- {x}" for x in inconsistent]
    fails = labels.get("plan_fails", [])
    if fails:
        lines.append(PLAN_FAILS_HEAD)
        lines += [f"- {x}" for x in fails]
    aside = labels.get("aside_limits", [])
    if aside:
        lines.append(ASIDE_HEAD)
        lines += [ASIDE_LINE.format(sid=a["statement_id"], why=a["why"]) for a in aside]
    threats = labels.get("threats", [])
    if threats:
        lines.append(THREATS_HEAD)
        lines += [threat_line(t) for t in threats]
    return "\n".join(lines)
