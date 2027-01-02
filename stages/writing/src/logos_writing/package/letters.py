"""The letters and lists that go with a submission: the cover letter, the checklist to go
through before submitting, and what changed since the last version.

Nothing is promised for the authors: every commitment a cover letter makes (originality, no
parallel submission, agreement of all authors, prior publication, conflicts of interest,
suggested reviewers) is a placeholder they complete and sign. The one sentence of content, the
main message, is the claim the researcher approved, in its approved words.
"""

from __future__ import annotations

from collections.abc import Callable

from logos_writing.edits import paired
from logos_writing.paper import Paper

TO_COMPLETE = "[[To be completed by the authors: {}]]"


def cover_letter(paper: Paper, message: str, article_type: str) -> str:
    """At most a page, after the usual shape of a submission letter."""
    lines = [
        "# Cover letter",
        "",
        f"Dear {TO_COMPLETE.format('the editor’s name')},",
        "",
        f"We submit the manuscript “{paper.title}” as {article_type} for consideration by "
        f"{TO_COMPLETE.format('the journal')}.",
        "",
        message.strip(),
        "",
        f"{TO_COMPLETE.format('why the work fits the journal, in two sentences')}",
        "",
        TO_COMPLETE.format(
            "that the manuscript is original, is not under consideration elsewhere, and that "
            "every author has read and agreed to its submission"
        ),
        "",
        TO_COMPLETE.format("any prior or related publication of this work, or none"),
        "",
        TO_COMPLETE.format("the competing interests of every author, or none"),
        "",
        TO_COMPLETE.format(
            "suggested reviewers, with why each is suited and that none has a conflict of "
            "interest; and any reviewer to exclude, with the reason"
        ),
        "",
        "Sincerely,",
        "",
        TO_COMPLETE.format("the corresponding author’s name, affiliation and email"),
        "",
    ]
    return "\n".join(lines)


def submission_checklist(
    *,
    status: str,
    words: tuple[int, int, int],
    reporting: str,
    placeholders: list[str],
    files: list[str],
    sources_to_check: int,
) -> str:
    """What to go through before submitting, each with its state. ``words``: the body's words
    and the profile's range."""
    body, low, high = words

    def row(item: str, ok: bool | None, note: str = "") -> str:
        mark = "done" if ok else ("for the authors" if ok is None else "open")
        return f"| {item} | {mark} | {note} |"

    lines = [
        "# Submission checklist",
        "",
        "| Item | State | Note |",
        "|---|---|---|",
        row("Readiness", status == "ready", f"the paper is {status}"),
        row(
            "Length within the profile",
            low * 0.8 <= body <= high * 1.2,
            f"{body} words; the profile asks {low}-{high}",
        ),
        row(
            "Reporting checklist",
            "missing" not in reporting or " 0 missing" in reporting,
            reporting,
        ),
        row(
            "Declarations and placeholders completed",
            not placeholders,
            f"{len(placeholders)} left" if placeholders else "",
        ),
        row(
            "References checked",
            sources_to_check == 0,
            f"{sources_to_check} to check" if sources_to_check else "",
        ),
        row("Cover letter completed and signed", None),
        row("Anonymized version, if the journal reviews blind", "anonymized.md" in files or None),
        row(
            "Files: manuscript, supplementary, source",
            all(f in files for f in ("paper.md", "Supplementary.md", "source.zip")),
        ),
        row(
            "Read aloud, and read by someone who has not read the draft",
            None,
            "always the authors' to do",
        ),
        "",
    ]
    return "\n".join(lines)


def changes_since(
    before: Paper | None,
    after: Paper,
    reasons: dict[str, str],
    printed: Callable[[str], str] = str,
) -> str:
    """Sentence by sentence, what changed between two versions, with why when an issue or a
    comment asked for it. ``reasons``: the issue each changed sentence answers, by sentence id.
    ``printed``: a sentence as the paper prints it (the file showed "{{P1-8}}" where the paper
    shows a value: COIL run 1356f196)."""
    lines = ["# Changes since the last version", ""]
    if before is None:
        return "\n".join([*lines, "This is the first version.", ""])
    changed = [
        (k, was, now)
        for k, was, now in (
            ("title", before.title, after.title),
            ("abstract", before.abstract, after.abstract),
        )
        if was != now
    ]
    added: list[tuple[str, str]] = []
    removed: list[tuple[str, str]] = []
    old, new = (
        {
            p.paragraph_id: [s.text for s in p.sentences]
            for part in x.sections
            for p in part.paragraphs
        }
        for x in (before, after)
    )
    for pid in [*new, *(k for k in old if k not in new)]:
        was, now = old.get(pid, []), new.get(pid, [])
        for i, j in paired(was, now):
            if j is None:
                removed.append((pid, was[i]))
            elif i is None:
                added.append((f"{pid}.s{j + 1}", now[j]))
            elif was[i] != now[j]:
                changed.append((f"{pid}.s{j + 1}", was[i], now[j]))
    lines += [f"{len(changed)} changed, {len(added)} added, {len(removed)} removed.", ""]
    for k, was, now in changed:
        why = f" (for {reasons[k]})" if k in reasons else ""
        lines += [
            f"- **{k}** changed{why}",
            f"  - before: {printed(was)}",
            f"  - after: {printed(now)}",
        ]
    lines += [f"- **{k}** added: {printed(x)}" for k, x in added]
    lines += [f"- **{k}** removed a sentence: {printed(x)}" for k, x in removed]
    return "\n".join(lines).rstrip() + "\n"
