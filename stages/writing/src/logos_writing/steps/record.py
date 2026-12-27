"""Data and Methods in prose, written once and fixed for the run: beside the statements, since
nothing they decide is read for it, and at the outline where that left a paragraph undone.

Each paragraph code writes from the package is said again by a model as an author says it, kept
only when code finds every name and value of the fixed sentences in it and a second reader finds
nothing added and nothing left out; else the paragraph keeps code's sentences. What is kept is
stored with the fixed sentences it was written from, so it stands only while code still writes
those sentences, and a paragraph already in prose is not written again."""

from __future__ import annotations

from typing import Any

from logos_engine import RunContext

from logos_writing.bank.mapping import section_steps
from logos_writing.paper import DraftParagraph, Frame
from logos_writing.record_prose import (
    READER,
    WRITER,
    ProseParagraph,
    ProseReading,
    carried_problems,
    found_by,
    reader_task,
    reading_problems,
    writer_task,
)
from logos_writing.steps.common import (
    RECORD_PROSE,
    ask,
    bank_frame_of,
    headings,
    out_of_time,
    side_by_side,
)
from logos_writing.tokens import count_problems, render
from logos_writing.verbalize import HELD, code_sections

#: Times a paragraph is written: once, and once more with what the reader found.
WRITINGS = 2


def _marks(paragraph: DraftParagraph, frame: Frame) -> dict[str, str]:
    """What each mark of the paragraph prints, so the words around it fit it."""
    labels = {k: k for k in frame.labels}
    return {
        mark: render(mark, frame.ledger, labels, lambda keys: ", ".join(keys))
        for mark in dict.fromkeys(HELD.findall(paragraph.text))
        if mark.startswith("{{")
    }


def _in_prose(
    ctx: RunContext,
    frame: Frame,
    heading: str,
    paragraph: DraftParagraph,
    steps: list[dict[str, Any]],
    elsewhere: list[str],
    rules: list[dict[str, Any]] = (),
) -> dict[str, Any]:
    """One paragraph: its prose when it carries the facts and the reader finds no fault in it,
    else nothing, with why."""
    facts = [s.text for s in paragraph.sentences]
    marks = _marks(paragraph, frame)
    pid = paragraph.paragraph_id

    # A count mark prints its noun: prose that types the noun again after it reads "2,904
    # records records". What code's own sentences already do is not held against the prose.
    counted = set(count_problems(" ".join(facts), frame.ledger))

    def carried(out: ProseParagraph, final: bool) -> list[str]:
        doubled = [
            x for x in count_problems(" ".join(out.sentences), frame.ledger) if x not in counted
        ]
        return carried_problems(facts, out.sentences) + doubled

    found: list[str] = []
    for writing in range(1, WRITINGS + 1):
        if writing > 1 and out_of_time(ctx):
            break  # past the stage's time a paragraph is not written again
        answer, left = ask(
            ctx,
            f"prose-{pid}" if writing == 1 else f"prose-{pid}-mend",
            role="stage",
            system=WRITER.format(heading=heading),
            task=writer_task(
                heading, paragraph, steps, marks, elsewhere, frame.spelling, found, rules
            ),
            schema=ProseParagraph,
            check=carried,
        )
        if left:
            return {"facts": facts, "sentences": [], "kept": "code", "why": left}
        sentences = [" ".join(t.split()) for t in answer.sentences]
        count = len(sentences)

        def in_range(out: ProseReading, final: bool, count: int = count) -> list[str]:
            return reading_problems(out, len(facts), count)

        reading, _ = ask(
            ctx,
            f"prose-read-{pid}" if writing == 1 else f"prose-read-{pid}-again",
            role="review",
            system=READER.format(heading=heading),
            task=reader_task(heading, paragraph, sentences, marks),
            schema=ProseReading,
            check=in_range,
        )
        found = found_by(reading)
        if not found:
            return {"facts": facts, "sentences": sentences, "kept": "prose", "why": []}
    return {"facts": facts, "sentences": [], "kept": "code", "why": found}


def record_prose(ctx: RunContext, frame: Frame) -> tuple[dict[str, Any], list[str]]:
    """The prose of Data and Methods by paragraph, and what the run should know of the
    paragraphs that keep code's sentences."""
    if not ctx.settings.record_prose:
        return {"paragraphs": {}}, []
    fixed = code_sections(frame.evidence, frame.sources, headings(frame.profile))
    held = next((step for step in ("outline", "axis") if ctx.exists(step, RECORD_PROSE)), None)
    before = ctx.read_json(held, RECORD_PROSE)["paragraphs"] if held else {}
    bank = bank_frame_of(ctx)
    # The writing guide's rules of each section, read once: the prose follows them as an edit of
    # the section's text would.
    from logos_writing.steps.reader import section_rules

    by_section: dict[str, list[dict[str, Any]]] = {}

    def rules_of(section_id: str) -> list[dict[str, Any]]:
        if section_id not in by_section:
            by_section[section_id] = section_rules(ctx, section_id)
        return by_section[section_id]

    kept: dict[str, Any] = {}
    jobs, order = [], []
    for sid, section in fixed.items():
        for p in section.paragraphs:
            facts = [s.text for s in p.sentences]
            mine = before.get(p.paragraph_id)
            # Written from these very sentences, it stands. One the statements' step could not
            # put in prose has had its writings: the outline that follows keeps code's sentences.
            if mine and mine["facts"] == facts and (mine.get("sentences") or held == "axis"):
                kept[p.paragraph_id] = mine
                continue
            steps = section_steps(sid, [p.move], bank.blueprint) if bank and p.move else []
            elsewhere = [q.text for q in section.paragraphs if q is not p]
            order.append(p.paragraph_id)
            jobs.append(
                lambda h=section.heading, p=p, steps=steps, elsewhere=elsewhere, sid=sid: _in_prose(
                    ctx, frame, h, p, steps, elsewhere, rules_of(sid)
                )
            )
    for pid, result in zip(order, side_by_side(ctx, jobs), strict=True):
        kept[pid] = result
    gaps = [
        f"record prose: {pid} keeps the sentences code writes ({'; '.join(r['why'][:2])})"
        for pid, r in kept.items()
        if r["kept"] == "code"
    ]
    return {"paragraphs": kept}, gaps
