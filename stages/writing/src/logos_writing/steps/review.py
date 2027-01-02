"""S14 Multi-Agent Peer Review: the editor reads the draft first (``steps/desk``), and sends it
back, holds it, or sends it on. Then the paper is reviewed the way a careful journal does it,
part by part against a fixed rubric (``rubrics``):

A. code scores what it can check (the numbers, the references, the exhibits, the declarations);
B. a checklist names what no reviewer may leave out; code answers the items it can;
C. each part is read twice, by its reviewer, without either reading seeing the other: once
   criteria first, once text first; the lower level stands, and a gap of two levels or more goes
   to an adjudicator;
D. one reading checks the parts against each other;
E. from the second round, each reviewer marks every issue it raised before, against the authors'
   response and what changed; a new issue on unchanged text is checked before it counts;
F. conflicting advice goes to the researcher;
G. every issue is routed by code to whoever can fix it: the revision, the authors, the
   experiment, or the system;
H. each part gets a state from conditions, never from its score, and the review a
   recommendation.

Every issue quotes the paper or says what is absent there, and code checks the quote; the
original reports are always kept."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Any, Literal

from logos_contract import Anchor, Finding, FindingCategory, Severity
from logos_engine import AskOption, RunContext, StepResult
from pydantic import BaseModel, Field

from logos_writing import desk as editor
from logos_writing import rubrics, style
from logos_writing.exhibits import tables
from logos_writing.feedback import Feedback
from logos_writing.package import reporting
from logos_writing.package.overlap import close, overlaps
from logos_writing.paper import (
    STORY_ROLES,
    Frame,
    Paper,
    ParagraphContract,
    paper_problems,
    problem_locator,
)
from logos_writing.prompts import (
    ADJUDICATE,
    ADJUDICATE_LATE,
    ADJUDICATE_REBUTTAL,
    CROSS_AUDIT,
    DISAGREE,
    ESCALATE,
    RUBRIC_A,
    RUBRIC_B,
    RUBRIC_MEMORY,
)
from logos_writing.render import cited_keys, markdown, numbering, reader_text, table_markdown
from logos_writing.steps import bank_writing
from logos_writing.steps.common import (
    DECISIONS,
    FIT_REPORT,
    GRAPH_DELTA,
    ISSUES,
    PAPER_JSON,
    REVIEWER_REPORTS,
    STORY_PLAN,
    ask,
    bank_frame_of,
    brief,
    case_of,
    frame_of,
    glossary,
    latest_paper,
    ledger_line,
    planned_paragraphs,
    side_by_side,
    sources_brief,
    stage_event,
    statements_brief,
    writing_ledger,
)
from logos_writing.steps.desk import DESK_ASKS_LEFT, Screen, carried, screen
from logos_writing.steps.draft import figure_titles
from logos_writing.steps.signoff import (
    ai_statement,
    back_matter,
    body_placeholders,
    paper_gates,
    reporting_rows,
)
from logos_writing.story import StoryPlan, story_brief
from logos_writing.structure import definition_problems

SCHEMA = "writing.paper/v1"
REVIEWED = "reviewed_draft.md"
SCORECARD = "Scorecard.json"
#: The review's memory across rounds: a send back to the review archives its outputs.
MEMORY = "review_memory"
RANK = {"critical": 0, "blocking": 0, "major": 1, "minor": 2}
CATEGORIES = {c.value for c in FindingCategory}
#: Who decides an issue's last severity when the writing reviewer calls it critical.
SPECIALIST = {"data": "method", "methods": "method"}
#: The criteria a part's measures hold below 4 while the section is outside its thresholds.
MEASURED = ("coherence", "clarity_format")
IssueSeverity = Literal["critical", "major", "minor"]


# ---------- what a reviewer answers ----------
class CriterionLevel(BaseModel):
    criterion: str
    level: int = Field(ge=0, le=4)
    evidence_refs: list[str] = Field(default_factory=list)
    reason: str


class ReviewIssue(BaseModel):
    n: int = Field(
        default=0,
        description="Only when your answer came back: the number there of the issue this replaces",
    )
    locator: str
    quote: str = Field(description='At most 25 words copied from the locator, or "absent"')
    criterion: str | None = None
    severity: IssueSeverity
    problem_kind: editor.ProblemKind
    problem: str = Field(min_length=1)
    fix: str = ""
    category: str = "other"
    needs: Literal["none", "record", "analysis"] = "none"
    needs_field: str = ""
    evidence_refs: list[str] = Field(default_factory=list)


class ChecklistAnswer(BaseModel):
    item: str
    answer: Literal["yes", "no", "n/a"]
    locator: str = ""
    note: str = ""


class PreviousIssue(BaseModel):
    issue_id: str
    status: Literal["resolved", "not_resolved", "rebuttal_accepted", "rebuttal_rejected"]
    evidence_refs: list[str] = Field(default_factory=list)
    note: str = ""


class BlockReview(BaseModel):
    levels: list[CriterionLevel] = Field(default_factory=list)
    issues: list[ReviewIssue] = Field(default_factory=list)
    checklist: list[ChecklistAnswer] = Field(default_factory=list)
    previous: list[PreviousIssue] = Field(default_factory=list)
    dropped: list[int] = Field(
        default_factory=list,
        description="Only when your answer came back: the numbers there of the issues you withdraw",
    )


class Adjudication(BaseModel):
    level: int = Field(ge=0, le=4)
    evidence_refs: list[str] = Field(min_length=1)
    reason: str


class RebuttalRuling(BaseModel):
    ruling: Literal["refutes", "partial", "irrelevant"]
    quote: str = ""


class LateRuling(BaseModel):
    holds: bool
    severity: IssueSeverity | None = None
    quote: str = ""


class SeverityRuling(BaseModel):
    issue_id: str
    severity: IssueSeverity
    quote: str = ""


class Escalation(BaseModel):
    rulings: list[SeverityRuling]


class Conflict(BaseModel):
    a: str
    b: str
    point: str
    stricter: Literal["a", "b"]


class ConflictsOut(BaseModel):
    conflicts: list[Conflict]


def same_disagreement(pairs: list[Conflict], by_id: dict[str, dict]) -> list[list[Conflict]]:
    """The conflicts grouped into disagreements, in order: pairs that share a comment, set the
    same two reviewers against each other and find the same one stricter are one disagreement,
    which the researcher is asked once (one comment set against three of another reviewer was
    asked three times, each with the same answer)."""
    groups: list[tuple[set[str], tuple[str, str], list[Conflict]]] = []
    for c in pairs:
        strict, other = (c.a, c.b) if c.stricter == "a" else (c.b, c.a)
        sides = (by_id[strict]["reviewer"], by_id[other]["reviewer"])
        home = next((g for g in groups if g[1] == sides and g[0] & {c.a, c.b}), None)
        if home is None:
            groups.append(({c.a, c.b}, sides, [c]))
        else:
            home[0].update((c.a, c.b))
            home[2].append(c)
    return [g[2] for g in groups]


# ---------- the paper, part by part ----------
def current_paper(ctx: RunContext, feedback: Feedback) -> tuple[Paper, int]:
    revised = feedback.load(ctx, "revised")
    if revised:
        return Paper.model_validate(revised["paper"]), int(revised["round"]) + 1
    return latest_paper(ctx, "journal_fit", "readback", "draft"), 1


def locate(problem: str, paper: Paper) -> str:
    head = re.match(r"^([a-z_]+): obligation", problem)
    if head and paper.section(head[1]):
        return head[1]
    return problem_locator(problem)


def repeat_problems(paper: Paper, frame: Frame) -> list[str]:
    """Model sentences that say again what another sentence says. A sentence code wrote states
    what the package states in the template's parallel form, and revision never rewrites it.
    The Conclusion's story sentences say again the main point and what it means, which the
    Introduction or Discussion said, in the statement's own words by design: not a repeat."""
    told = dict(paper.sentences())
    trusted = {sid for sid, s in told.items() if s.origin == "code" or frame.trusted(s)}
    out = []
    for x in style.repeats([(sid, s.text) for sid, s in told.items()]):
        sid, _, rest = x.partition(": repeats ")
        twin = rest.split(";", 1)[0]
        if sid in trusted:
            continue
        both = [told.get(sid), told.get(twin)]
        if (
            sid.startswith("conclusion-")
            and all(s is not None and s.role in STORY_ROLES for s in both)
            and both[0].statements
            and set(both[0].statements) & set(both[1].statements)
        ):
            continue
        out.append(x)
    return out


class View:
    """What each part shows its reviewer, and the places an issue on it may point to."""

    def __init__(self, paper: Paper, frame: Frame, read: editor.Reading):
        self.paper, self.frame, self.read = paper, frame, read
        self.tables = tables(frame.evidence)
        self.figures = figure_titles(frame)
        # Each exhibit as the reader sees it: its number, its caption and, for a table, its rows.
        self.labels = numbering(paper, set(self.tables) | set(self.figures))
        read.texts["keywords"] = ", ".join(paper.keywords)
        for key, title in self.figures.items():
            read.texts[key] = f"**{self.labels.get(key, key)}.** {title}"
        for key, table in self.tables.items():
            read.texts[key] = table_markdown(table, self.labels.get(key, key))
        self.cited = cited_keys(paper)

    def called(self) -> dict[str, str]:
        """What the paper prints for a place, by which a reviewer may name it: "Table 2",
        "Conclusion"."""
        return {label: key for key, label in self.labels.items()} | {
            s.heading: s.section_id for s in self.paper.sections
        }

    def sentences(self, section_id: str) -> list[tuple[str, str]]:
        sec = self.paper.section(section_id)
        if sec is None:
            return []
        return [row for p in sec.paragraphs for row in self.read.sentences[p.paragraph_id]]

    def locators(self, part: rubrics.Part) -> set[str]:
        out: set[str] = set()
        for sid in part.sections:
            if sid in ("title", "abstract", "keywords"):
                out.add(sid)
            elif sid == "exhibits":
                out |= set(self.tables) | set(self.figures)
                out |= {
                    pid
                    for pid, rows in self.read.sentences.items()
                    if any(re.search(r"\b(Table|Figure)\b", t) for _, t in rows)
                }
            elif sid == "references":
                out |= set(self.cited)
                out |= {s for s, x in self.paper.sentences() if "[@" in x.text}
            elif self.paper.section(sid) is not None:
                out.add(sid)
                for p in self.paper.section(sid).paragraphs:
                    out.add(p.paragraph_id)
                    out |= {s for s, _ in self.read.sentences[p.paragraph_id]}
        return {x for x in out if x in self.read.texts or x in self.cited}

    def text(self, part: rubrics.Part) -> str:
        lines: list[str] = []
        for sid in part.sections:
            if sid == "title":
                lines.append(f"⟨title⟩ {self.read.texts['title']}")
            elif sid == "abstract":
                lines.append(f"⟨abstract⟩ {self.read.texts['abstract']}")
            elif sid == "keywords":
                lines.append(f"⟨keywords⟩ {self.read.texts['keywords']}")
            elif sid == "exhibits":
                lines += [f"⟨{k}⟩ {self.read.texts[k]}" for k in [*self.tables, *self.figures]]
                lines += [
                    f"⟨{s}⟩ {t}"
                    for pid in sorted(self.locators(part))
                    for s, t in self.read.sentences.get(pid, [])
                ]
            elif sid == "references":
                by_key = {s.key: s for s in self.frame.sources}
                lines += [f"⟨{k}⟩ {by_key[k].citation}" for k in self.cited if k in by_key]
                lines += [
                    f"⟨{s}⟩ {self.read.texts[s]}" for s in sorted(self.locators(part)) if ".s" in s
                ]
            else:
                sec = self.paper.section(sid)
                if sec is None:
                    continue
                lines.append(f"## {sec.heading} ⟨{sid}⟩")
                for p in sec.paragraphs:
                    lines += [f"⟨{s}⟩ {t}" for s, t in self.read.sentences[p.paragraph_id]]
                    lines.append("")
        return "\n".join(lines).strip()

    def unchanged(self, locator: str, before: Paper | None) -> bool:
        """The text a locator points to reads as it did in the paper reviewed before."""
        if before is None:
            return False
        old = (
            dict(before.texts())
            | {sid: s.text for sid, s in before.sentences()}
            | {s.section_id: " ".join(p.text for p in s.paragraphs) for s in before.sections}
        )
        new = (
            dict(self.paper.texts())
            | {sid: s.text for sid, s in self.paper.sentences()}
            | {s.section_id: " ".join(p.text for p in s.paragraphs) for s in self.paper.sections}
        )
        return locator in old and old.get(locator) == new.get(locator)


def refs_known(frame: Frame, paper: Paper, view: View) -> set[str]:
    """Every id an evidence ref may name."""
    return (
        {sid for sid, _ in paper.sentences()}
        | paper.locators()
        | set(frame.ledger)
        | set(frame.statements)
        | {s.key for s in frame.sources}
        | {s.key for s in frame.candidates}
        | set(rubrics.ITEMS)
        | {o.obligation_id for o in frame.evidence.obligations}
        | set(view.tables)
        | set(view.figures)
        | {"title", "abstract", "keywords"}
    )


#: What a reviewer copies or types around a name: "⟨abstract⟩", "`results-2`".
AROUND = " \t\n⟨⟩<>[](){}`'\"“”‘’.,;:"


def named(name: str, ids: Iterable[str], called: Mapping[str, str] | None = None) -> str | None:
    """The id a reviewer means by what it wrote: the id itself inside marks, the id with its
    words after it ("C12 One concept, one name", "abstract.s4"), or what the paper prints for it
    ("Table 2", "Conclusion"); the longest that fits. None when it names none. Thirteen of the
    fifteen reviewers of COIL run c8ae194c had their whole review sent back for such names
    alone, and one gave up a "no" to have its answer taken."""
    said = name.strip(AROUND)
    known = {i.casefold(): i for i in ids}
    names = {k.casefold(): v for k, v in (called or {}).items() if v.casefold() in known} | known
    low = said.casefold()
    if low in names:
        return names[low]
    fits = [k for k in names if k and low.startswith(k) and not re.match(r"[\w-]", low[len(k) :])]
    return names[max(fits, key=len)] if fits else None


#: The fewest words of a quote that, standing in the text on their own, still say where it is.
QUOTE_RUN = 5


def as_it_stands(quote: str, texts: list[str]) -> str:
    """A quote as the paper holds it: one over the limit is cut to its first words, one that
    leaves words out with an ellipsis is its longest piece, when those stand in the text; one
    copied with a word changed is the longest run of its words that does, half of it at least
    (COIL run 7: a part of the review read again for one word, 27 seconds)."""
    held = [editor.normal(t) for t in texts]

    def stands(piece: str) -> bool:
        words = editor.normal(piece).strip(" .\"'")
        return bool(words) and any(words in t for t in held)

    pieces = sorted(re.split(r"\s*(?:\[?…\]?|\[?\.\.\.\]?)\s*", quote), key=len, reverse=True)
    for piece in dict.fromkeys([quote, *pieces]):
        cut = " ".join(piece.split()[: editor.MAX_QUOTE_WORDS])
        if stands(cut):
            return cut
    words = quote.split()[: editor.MAX_QUOTE_WORDS]
    for size in range(len(words) - 1, max(QUOTE_RUN, (len(words) + 1) // 2) - 1, -1):
        for start in range(len(words) - size + 1):
            run = " ".join(words[start : start + size])
            if stands(run):
                return run
    return quote


def settle(
    out: BlockReview,
    asked: list[str],
    items: list[str],
    previous: Iterable[str],
    locators: set[str],
    known: set[str],
    read: editor.Reading,
    called: Mapping[str, str],
    home: str,
) -> None:
    """What a review names, by id: code reads the names, so an answer is never sent back for
    the form of one. An issue whose quote stands elsewhere in the part is placed there, with
    the sentence it stands in among its refs. ``called``: what the paper prints for a place;
    ``home``: the place of an issue that names none."""
    for lv in out.levels:
        lv.criterion = named(lv.criterion, asked) or lv.criterion
        lv.evidence_refs = _refs(lv.evidence_refs, known, called)
    # A level on a criterion no one asked for scores nothing (code scores that one): it goes. Sent
    # back for it, the reviewer could not take it out, as an answer that comes back only adds to
    # the one before (``filled``): COIL's cross-section audit was sent back three times over the
    # criterion its own prompt calls scored by code.
    out.levels = [lv for lv in out.levels if lv.criterion in asked]
    for a in out.checklist:
        a.item = named(a.item, items) or a.item
    for p in out.previous:
        p.issue_id = named(p.issue_id, previous) or p.issue_id
    places = [x for x in read.texts if x in locators]
    for i in out.issues:
        i.criterion = (named(i.criterion, asked) or i.criterion) if i.criterion else None
        i.evidence_refs = _refs(i.evidence_refs, known, called)
        place = named(i.locator, locators, called)
        if i.problem_kind == "missing":
            i.quote = editor.ABSENT
        if i.quote.strip().lower() != editor.ABSENT:
            i.quote = as_it_stands(i.quote, [read.texts[x] for x in places])
            # its own place first, then the narrowest that holds it: a sentence before a section
            spot = next(
                (
                    x
                    for x in ([place] if place else []) + sorted(places, key=_width)
                    if editor.quote_found(editor.DeskEvidence(locator=x, quote=i.quote), read)
                ),
                None,
            )
            if spot is not None:
                place = spot
                inside = {*read.sentence_ids(spot), spot}
                if not set(i.evidence_refs) & inside:
                    held = editor.DeskEvidence(locator=spot, quote=i.quote)
                    i.evidence_refs += (editor.quoted_sentences(held, read) or [spot])[:1]
        if place is None and named(i.locator, read.texts, called) is None:
            place = home
        i.locator = place or i.locator


def _refs(refs: list[str], known: set[str], called: Mapping[str, str]) -> list[str]:
    """The refs that name something the reviewer was given, each by its id, once."""
    return list(dict.fromkeys(r for x in refs if (r := named(x, known, called)) is not None))


def _width(place: str) -> int:
    return 0 if ".s" in place else 1 if "-" in place else 2


def filled(out: BlockReview, before: BlockReview | None) -> None:
    """An answer that came back gives only what it changes: the rest stands from the one before
    it. An issue replaces the one it numbers or repeats; one it does not name stays."""
    if before is None:
        return
    for field, key in (("levels", "criterion"), ("checklist", "item"), ("previous", "issue_id")):
        rows = {getattr(x, key): x for x in getattr(before, field)}
        rows |= {getattr(x, key): x for x in getattr(out, field)}
        setattr(out, field, list(rows.values()))
    kept: dict[int, ReviewIssue] = dict(enumerate(before.issues, start=1))
    free, added = set(kept), []
    for i in out.issues:
        n = i.n if i.n in free else next((k for k in sorted(free) if _same(i, kept[k])), None)
        if n is None:
            added.append(i)
        else:
            free.discard(n)
            kept[n] = i
    for n in out.dropped:
        if n in free:
            kept.pop(n)
    out.issues = [*kept.values(), *added]
    out.dropped = []
    for i in out.issues:
        i.n = 0


def _same(a: ReviewIssue, b: ReviewIssue) -> bool:
    quotes = editor.normal(a.quote), editor.normal(b.quote)
    return (
        editor.normal(a.problem) == editor.normal(b.problem)
        or (quotes[0] == quotes[1] != editor.ABSENT and a.criterion == b.criterion)
        or (a.locator, a.criterion, a.problem_kind) == (b.locator, b.criterion, b.problem_kind)
    )


def block_problems(
    out: BlockReview,
    asked: list[str],
    items: list[str],
    previous: dict[str, dict],
    locators: set[str],
    known: set[str],
    read: editor.Reading,
    unchanged,
    *,
    quotes: bool,
    called: Mapping[str, str] | None = None,
    home: str = "",
) -> list[str]:
    """What a reading of one part breaks. What code knows is set first, never asked: the id a
    name means, where a quote stands and in which sentence (``settle``); a ref that names nothing
    the reviewer was given is dropped (what the reading still owes by its refs is asked below),
    and an issue on a missing thing has no words to quote."""
    settle(out, asked, items, previous, locators, known, read, called or {}, home)
    # An issue of the last round whose text did not change, and which the authors did not rebut,
    # is not resolved: code knows it, so it marks it, whatever the reading says or leaves out.
    # A mark on what was no issue of this part is dropped.
    out.previous = [p for p in out.previous if p.issue_id in previous]
    marks = {p.issue_id: p for p in out.previous}
    for pid, old in previous.items():
        if not unchanged(old["locator"]) or old.get("response", {}).get("outcome") == "rebutted":
            continue
        if pid not in marks:
            out.previous.append(
                PreviousIssue(
                    issue_id=pid,
                    status="not_resolved",
                    note="the text did not change and the authors did not rebut it",
                )
            )
        elif marks[pid].status == "resolved":
            marks[pid].status = "not_resolved"
    problems = []
    given = [lv.criterion for lv in out.levels]
    problems += [f"give a level to {c}" for c in asked if c not in given]
    problems += [f"{c} has two levels" for c in set(given) if given.count(c) > 1]
    for lv in out.levels:
        if lv.level <= 2 and not any(i.criterion == lv.criterion for i in out.issues):
            problems.append(f"{lv.criterion}: a level of {lv.level} needs an issue on it")
        if lv.level == 4 and not lv.evidence_refs:
            problems.append(f"{lv.criterion}: a level of 4 needs a ref")
    for n, i in enumerate(out.issues, start=1):
        at = f"issue {n}"
        if i.locator not in locators:
            problems.append(
                f"{at}: {i.locator} is not a place in this part, whose sections are "
                f"{', '.join(sorted(x for x in locators if _width(x) == 2))}"
            )
        elif (
            quotes
            and i.quote.strip().lower() != editor.ABSENT
            and not editor.quote_found(editor.DeskEvidence(locator=i.locator, quote=i.quote), read)
        ):
            problems.append(f"{at}: the quote is not at {i.locator} word for word")
    answered = {a.item for a in out.checklist}
    problems += [f"answer checklist item {i}" for i in items if i not in answered]
    marked = {p.issue_id for p in out.previous}
    # What is left to ask: the issues whose text changed or which the authors rebutted.
    problems += [f"mark the previous issue {i}" for i in previous if i not in marked]
    return problems


# ---------- one part ----------
def read_part(
    ctx: RunContext,
    part: rubrics.Part,
    round_: int,
    task: dict[str, Any],
    asked: list[str],
    items: list[str],
    previous: dict[str, dict],
    view: View,
    known: set[str],
    before: Paper | None,
) -> tuple[dict, list[str]]:
    """Two independent readings of one part, joined: the lower level of each criterion, both
    readings' issues, and an adjudicator's level where they are far apart."""
    locators = view.locators(part) | {part.sections[0]} | set(items) | set(task.get("slots", []))
    called, home = view.called(), part.sections[0]
    role = ctx.settings.reviewer_model_roles.get(part.reviewer, "review")
    readings: dict[str, BlockReview] = {}
    gaps: list[str] = []
    passes = ("A", "B")[: ctx.settings.review_passes]

    def reading(name: str) -> tuple[BlockReview, list[str]]:
        ctx.checkpoint()
        checks = [0]

        def check(out: BlockReview, _final: bool) -> list[str]:
            checks[0] += 1
            return block_problems(
                out,
                asked,
                items,
                previous,
                locators,
                known,
                view.read,
                lambda loc: view.unchanged(loc, before),
                quotes=checks[0] == 1,
                called=called,
                home=home,
            )

        def whole(out: BlockReview, last: BlockReview | None) -> list[str]:
            settle(out, asked, items, previous, locators, known, view.read, called, home)
            filled(out, last)
            return []

        system = (
            (RUBRIC_A if name == "A" else RUBRIC_B)
            + (RUBRIC_MEMORY if previous else "")
            + (bank_writing.BANK_REVIEW if task.get("bank") else "")
        )
        return ask(
            ctx,
            f"review-{round_}-{part.key}-{name}",
            role=role,
            system=system,
            task={**task, "kind": "rubric", "pass": name},
            schema=BlockReview,
            check=check,
            whole=whole,
        )

    # The readings never see each other's answer: they run at once.
    made = side_by_side(ctx, [lambda name=name: reading(name) for name in passes])
    for name, (out, left) in zip(passes, made, strict=True):
        readings[name] = out
        gaps += [f"{part.key} reading {name}: {p}" for p in left]
    levels: dict[str, dict] = {}
    for criterion in asked:
        got = {
            name: next((lv for lv in r.levels if lv.criterion == criterion), None)
            for name, r in readings.items()
        }
        got = {k: v for k, v in got.items() if v is not None}
        if not got:
            continue
        values = [lv.level for lv in got.values()]
        entry: dict[str, Any] = {
            "readings": {k: v.model_dump() for k, v in got.items()},
            "level": min(values),
        }
        if len(values) == 2 and abs(values[0] - values[1]) >= ctx.settings.adjudicate_gap:
            ruling, left = ask(
                ctx,
                f"adjudicate-{round_}-{part.key}-{criterion}",
                role="review",
                system=ADJUDICATE,
                task={
                    "kind": "adjudicate",
                    "criterion": criterion,
                    "part": task["part"],
                    "readings": entry["readings"],
                },
                schema=Adjudication,
                check=lambda o, _f: (
                    [f"unknown refs {[r for r in o.evidence_refs if r not in known]}"]
                    if any(r not in known for r in o.evidence_refs)
                    else []
                ),
            )
            entry["adjudicated"] = ruling.model_dump()
            entry["level"] = ruling.level
            gaps += [f"{part.key} adjudication: {p}" for p in left]
        levels[criterion] = entry
    issues, seen = [], set()
    for name, r in readings.items():
        for i in r.issues:
            key = (i.locator, i.criterion, i.problem_kind)
            if key in seen:
                continue
            seen.add(key)
            issues.append({**i.model_dump(), "pass": name})
    checklist = {}
    for r in readings.values():
        for a in r.checklist:
            # Two readings that differ on an item: "no" stands, for the item to be looked at.
            if a.item not in checklist or a.answer == "no":
                checklist[a.item] = a.model_dump()
    marked: dict[str, dict] = {}
    for r in readings.values():
        for p in r.previous:
            # The stricter mark stands: an issue one reading still finds stays open.
            if p.issue_id not in marked or p.status in ("not_resolved", "rebuttal_rejected"):
                marked[p.issue_id] = p.model_dump()
    return {
        "part": part.key,
        "block": part.block,
        "reviewer": part.reviewer,
        "levels": levels,
        "issues": issues,
        "checklist": checklist,
        "previous": marked,
        "readings": {k: v.model_dump(mode="json") for k, v in readings.items()},
    }, gaps


# ---------- issues ----------
def _issue(n: str, reviewer: str, block: str, **kw) -> dict:
    out = {
        "issue_id": n,
        "comment_id": n,
        "reviewer": reviewer,
        "block": block,
        "criterion": None,
        "severity": "major",
        "locator": "paper",
        "quote": editor.ABSENT,
        "problem_kind": "missing",
        "problem": "",
        "fix": "",
        "category": "other",
        "needs": "none",
        "needs_field": "",
        "evidence_refs": [],
        "verified_by": "model",
        "late": False,
        "escalated_from": None,
        "researcher_decision": "none",
        "history": [],
        "notes": [],
        "settled": False,
        **kw,
    }
    out["issue"] = out["problem"]
    out["suggestion"] = out["fix"]
    out["needs_analysis"] = out["fix"] if out["needs"] == "analysis" else ""
    return out


def record_holds(pkg, path: str) -> bool:
    """Whether the record holds a value at a dotted path ("GAP:…" never)."""
    if not path or path.startswith("GAP:"):
        return False
    node: Any = pkg.model_dump(mode="json")
    for part in re.split(r"\.|\[\]", path.strip(".")):
        if not part:
            continue
        if isinstance(node, list):
            node = [x.get(part) for x in node if isinstance(x, dict)]
            node = [x for x in node if x not in (None, "", [], {})]
        elif isinstance(node, dict):
            node = node.get(part)
        else:
            return False
        if node in (None, "", [], {}):
            return False
    return True


#: A value of the record, printed: a digit in a code sentence's quote.
PRINTED_VALUE = re.compile(r"\d")


def route_of(issue: dict, frame: Frame, read: editor.Reading) -> str:
    """Who fixes an issue, as code reads it: a new analysis is the experiment's; a fact the
    record lacks, the authors'; a code-written sentence changes only with the record (its value)
    or with its template (its wording); the rest is the revision's."""
    if issue["needs"] == "analysis":
        return "experiment"
    if issue["needs"] == "record":
        if record_holds(frame.evidence.pkg, issue["needs_field"]):
            issue["needs"] = "none"
            issue["notes"].append(f"the record holds it: {issue['needs_field']}")
        else:
            return "author"
    if not frame.cards and editor.LITERATURE.search(issue["problem"]):
        return "author"
    quoted = (
        editor.quoted_sentences(
            editor.DeskEvidence(locator=issue["locator"], quote=issue["quote"]), read
        )
        if issue["quote"].strip().lower() != editor.ABSENT
        else []
    )
    if quoted and all(read.origins.get(s) == "code" for s in quoted):
        if issue["needs"] == "record" or PRINTED_VALUE.search(issue["quote"]):
            return "author"
        issue["notes"].append("template defect: the wording code writes, for the developers")
        return "system"
    return "revision"


#: The checklist items whose issues bear on the study's soundness.
SCIENTIFIC_ITEMS = {i.item_id for i in rubrics.CHECKLIST if i.scientific}


def researcher_directives(tag: str, point: str, said: str, locators: list[str]) -> list[dict]:
    """The researcher's own answer to two reviewers who disagree, as an issue for the revision at
    each place the reviewers named: what the researcher said is what the revision does."""
    if not said:
        return []
    out = []
    for k, where in enumerate(dict.fromkeys(locators), start=1):
        mine = _issue(
            f"researcher-{tag}-{k}",
            "researcher",
            "researcher",
            locator=where,
            severity="major",
            problem=f"On {point}, the researcher decided: {said}",
            fix=said,
            verified_by="researcher",
            route="revision",
        )
        mine["decision_class"] = decision_class(mine)
        out.append(mine)
    return out


def decision_class(issue: dict) -> str:
    """What the researcher may decide on an issue: a fault code verified is closed only by
    fixing it; a scientific one only with evidence; the rest at the researcher's word."""
    if issue["verified_by"] == "code":
        return "correctness"
    if (
        (
            issue["reviewer"] in ("method", "evidence", "cross")
            and RANK.get(issue["severity"], 2) <= 1
        )
        or issue["needs"] == "analysis"
        or set(issue["evidence_refs"]) & SCIENTIFIC_ITEMS
    ):
        return "scientific"
    return "other"


def part_state(part: dict, open_issues: list[dict], failing: set[str], code_zero: bool) -> str:
    """A part's state from conditions: a verified critical fault fails it; only what the authors
    must supply blocks it; a low level or an open fault for the revision keeps it in revision."""
    if (
        failing
        or code_zero
        or any(i["severity"] == "critical" and i["verified_by"] == "code" for i in open_issues)
    ):
        return "CRITICAL_FAIL"
    low = any(e["level"] is not None and e["level"] <= 1 for e in part["levels"].values())
    fixable = [
        i for i in open_issues if i["route"] == "revision" and RANK.get(i["severity"], 2) <= 1
    ]
    if low or fixable:
        return "REVISE"
    if any(i["route"] == "author" for i in open_issues):
        return "BLOCKED"
    return "PASS"


def score_of(levels: dict[str, dict], block: rubrics.Block) -> float | None:
    """Σ(weight × level / 4) over the criteria that apply, rescaled to 100."""
    applied = [
        (block.criterion(c).weight, e["level"])
        for c, e in levels.items()
        if e.get("level") is not None and block.criterion(c) is not None
    ]
    total = sum(w for w, _ in applied)
    if not total:
        return None
    return round(sum(w * lv / 4 for w, lv in applied) * 100 / total, 1)


def recommendation(states: dict[str, str], parts: list[dict], backlog: list[dict]) -> str:
    """The review's own recommendation, first rule that holds: never a decision of the editor's,
    and never accept while the authors still owe information."""
    open_ = [i for i in backlog if not i["settled"]]
    zeros = sum(
        states[p["part"]] == "REVISE" and any(e.get("level") == 0 for e in p["levels"].values())
        for p in parts
    )
    if "CRITICAL_FAIL" in states.values() or zeros >= 3:
        return "reject-and-rewrite"
    if any(i["route"] == "revision" and RANK.get(i["severity"], 2) <= 1 for i in open_):
        return "major"
    if "BLOCKED" in states.values():
        return "pending-author-information"
    if any(i["severity"] == "minor" for i in open_):
        return "minor"
    return "accept"


def _finding(c: dict) -> Finding:
    severity = "blocking" if c["severity"] in ("critical", "blocking") else c["severity"]
    return Finding(
        finding_id=c["comment_id"],
        anchor=Anchor(locator=c["locator"]),
        severity=Severity(severity),
        category=FindingCategory(c["category"] if c["category"] in CATEGORIES else "other"),
        issue=c["issue"],
        suggestion=c["suggestion"] or None,
        author="reviewer",
        open=not c["settled"],
    )


def editor_issues(desk: Screen) -> list[dict]:
    """Fatal reasons sent on to review all the same, or why review did not run: critical
    issues for a person, never for the revision, so no review can pass over them."""
    out = [
        _issue(
            f"editor-{n}",
            "editor",
            "editor",
            locator=(r.get("evidence") or [{"locator": "paper"}])[0]["locator"],
            severity="critical",
            problem=r["line"],
            verified_by="code",
            route="editor",
        )
        for n, r in enumerate(desk.open_fatal, start=1)
    ]
    out += [
        _issue(
            f"editor-stop-{n}",
            "editor",
            "editor",
            severity="critical",
            problem=f"review did not run: {p}",
            verified_by="code",
            route="editor",
        )
        for n, p in enumerate(desk.stop, start=1)
    ]
    for i in out:
        i["decision_class"] = "correctness"
    return out


def held(ctx: RunContext, desk: Screen, paper: Paper, frame, round_: int) -> StepResult:
    """The editor sent the paper back, or held it: no reviewer reads it."""
    outputs = {**desk.outputs, PAPER_JSON: paper.model_dump(mode="json")}
    if desk.outcome == "return":
        return StepResult(outputs=outputs, next=desk.next)
    backlog = editor_issues(desk)
    plain = markdown(
        paper,
        frame.ledger,
        frame.sources,
        tables(frame.evidence),
        figure_titles(frame),
        polish=frame.polish,
    )
    ctx.publish_review_blocking(
        round_, (REVIEWED, SCHEMA, plain), [_finding(c) for c in backlog], False
    )
    stage_event(
        ctx,
        "reviewed",
        {
            "round": round_,
            "passed": False,
            "critical": len(backlog),
            "major": 0,
            "minor": 0,
            "recommendation": "not-reviewed",
            "sections": {},
        },
        summary=f"Review round {round_}: not run, the editor held the paper",
    )
    return StepResult(
        outputs={
            **outputs,
            REVIEWER_REPORTS: {"round": round_, "reports": {}, "not_run": desk.outcome},
            ISSUES: {"round": round_, "issues": backlog},
            DECISIONS: {"decisions": []},
        },
        next=desk.next,
        review_complete=False,
    )


def _home(part: str, paper: Paper) -> str:
    """The section a part reads, as a locator."""
    head = part.split("@")[-1].split("+")[0]
    return head if head in paper.locators() else "paper"


# ---------- the review ----------
def run(ctx: RunContext, feedback: Feedback) -> StepResult:
    frame = frame_of(ctx)
    paper, round_ = current_paper(ctx, feedback)
    # The editor reads the draft as it arrives, never a revision of it.
    desk = screen(ctx, feedback, paper, frame) if round_ == 1 else carried(feedback, ctx)
    if desk.outcome == "return" or desk.outcome.startswith("stopped"):
        return held(ctx, desk, paper, frame, round_)
    pkg = frame.evidence.pkg
    memory = feedback.load(ctx, MEMORY) or {"rounds": []}
    memory["rounds"] = [r for r in memory["rounds"] if r["round"] < round_]
    prior = memory["rounds"][-1] if memory["rounds"] else None
    before = Paper.model_validate(prior["paper"]) if prior else None
    log = feedback.load(ctx, "changelog") or []
    responses = {
        i["issue_id"]: i for r in log if prior and r["round"] == prior["round"] for i in r["issues"]
    }
    changed = {
        d["sentence_id"] for r in log if prior and r["round"] == prior["round"] for d in r["diff"]
    }

    # A. What code checks and scores.
    gates = paper_gates(
        ctx,
        frame,
        paper,
        body_placeholders(paper),
        None,
        None,
        None,
        feedback.load(ctx, editor.STATE),
    )
    show = reader_text(
        paper,
        frame.ledger,
        frame.sources,
        set(tables(frame.evidence)) | set(figure_titles(frame)),
        frame.polish,
    )
    read = editor.reading(paper, show)
    view = View(paper, frame, read)
    known = refs_known(frame, paper, view)
    by_key = {s.key: s for s in frame.sources}
    matter, _ = back_matter(pkg, ai_statement(ctx, feedback.load(ctx, "approvals") or []))
    written = {s.section_id for s in matter}
    scores = rubrics.code_scores(
        gates,
        frame,
        [by_key[k] for k in view.cited if k in by_key],
        [k for k in view.cited if k not in by_key],
        {
            "ai_use": any("ai" in s for s in written),
            "availability": any("availability" in s for s in written),
        },
    )
    fit = ctx.read_json("journal_fit", FIT_REPORT) if ctx.exists("journal_fit", FIT_REPORT) else {}
    measures = fit.get("after", {})
    defined = definition_problems(paper, frame, list(glossary(pkg)["define"]))

    checklist_rows = reporting_rows(ctx, frame, paper)

    # B. The checklist: code's answers are facts the reviewers read, never questions.
    answers = rubrics.code_answers(paper, frame, gates, measures, defined)
    gaps_in_checklist = reporting.faults(checklist_rows)
    answers["C17"] = rubrics.Answer(
        "no" if gaps_in_checklist else "yes",
        "methods",
        "; ".join(gaps_in_checklist[:3]) or reporting.summary(checklist_rows),
    )
    failing_by_section: dict[str, set[str]] = {}
    for g in gates:
        if g.level == "fatal" and g.status == "failed":
            for p in g.problems:
                sec = read.section_of(locate(p, paper)) or locate(p, paper)
                failing_by_section.setdefault(sec, set()).add(f"{g.gate}: {p}")

    # Code's own findings, as before: every problem the paper's checks raise.
    code = [
        _issue(
            f"code-{n}",
            "code",
            "code",
            locator=locate(p, paper),
            severity="critical",
            category="evidence",
            problem=p,
            verified_by="code",
        )
        for n, p in enumerate(paper_problems(paper, frame), start=1)
    ]
    code += [
        _issue(
            f"code-r{n}",
            "code",
            "code",
            locator=locate(p, paper),
            severity="major",
            problem=p,
            verified_by="code",
        )
        for n, p in enumerate(repeat_problems(paper, frame), start=1)
    ]
    code += [
        _issue(
            f"code-o{n}",
            "code",
            "references",
            locator=p.split(":", 1)[0],
            severity="major",
            problem=p,
            verified_by="code",
        )
        for n, p in enumerate(
            close(overlaps(paper, list(frame.sources) + list(frame.candidates), frame.terms)),
            start=1,
        )
    ]
    kept_wide = (
        ctx.read_json("readback", GRAPH_DELTA)["kept_widened"]
        if ctx.exists("readback", GRAPH_DELTA)
        else []
    )
    code += [
        _issue(
            f"code-w{n}",
            "code",
            "code",
            locator=w["sentence_id"],
            severity="major",
            category="framing",
            problem=f"kept wider than {w['match']} at the researcher's choice: {w['claim']}",
            fix=f"at most “{w['allowed']}”",
            verified_by="code",
        )
        for n, w in enumerate(kept_wide, start=1)
        if w["sentence_id"] in paper.locators()
    ]
    for item_id, a in answers.items():
        if a.answer == "no" and a.by == "code":
            item = rubrics.ITEMS[item_id]
            code.append(
                _issue(
                    f"code-{item_id}",
                    "code",
                    item.block,
                    locator=a.locator if a.locator in paper.locators() else "paper",
                    severity="major",
                    problem=f"Checklist {item_id} not met: {item.text}. {a.note}",
                    evidence_refs=[item_id],
                    verified_by="code",
                )
            )
        elif a.needs_field and a.answer != "no":
            code.append(
                _issue(
                    f"code-{item_id}",
                    "code",
                    rubrics.ITEMS[item_id].block,
                    locator=a.locator if a.locator in paper.locators() else "paper",
                    severity="major",
                    problem=f"Checklist {item_id}: {a.note}",
                    needs="record",
                    needs_field=a.needs_field,
                    evidence_refs=[item_id],
                    verified_by="code",
                )
            )

    # C, E. Each part, read twice.
    study = brief(frame.evidence, case_of(ctx))
    story = story_brief(
        StoryPlan.model_validate(ctx.read_json("outline", STORY_PLAN)), frame.statements
    )
    prior_parts = {p["part"]: p for p in (prior or {}).get("parts", [])}
    prior_issues = {i["issue_id"]: i for i in (prior or {}).get("issues", [])}
    results: list[dict] = []
    gaps: list[str] = []
    parts = rubrics.parts_of(paper)
    # With a Writing Bank snapshot, what its rules found in this paper, for the writing reviewer to
    # confirm (logos spec 11, WB-612).
    bank_checks = (
        bank_writing.paper_checks(
            ctx, paper, [ParagraphContract.model_validate(p) for p in planned_paragraphs(ctx)]
        )
        if bank_frame_of(ctx) is not None
        else None
    )

    def reader_of(part: rubrics.Part):
        """What code scored of the part, and the reading of the rest: a call to make, or the
        result that stands without one."""
        block = rubrics.RUBRICS[part.block]
        own_scores = {c: s for (b, c), s in scores.items() if b == part.block}
        asked = [
            c.criterion_id
            for c in block.criteria
            if c.criterion_id not in own_scores
            or (
                own_scores[c.criterion_id].level is None
                and own_scores[c.criterion_id].not_assessable is None
            )
        ]
        items = [
            i.item_id
            for i in rubrics.CHECKLIST
            if i.block == part.block and i.item_id not in answers
        ]
        locs = view.locators(part) | {part.sections[0]}
        previous = {
            iid: {**i, "response": responses.get(iid, {})}
            for iid, i in prior_issues.items()
            if i["locator"] in locs and not i["settled"] and i["reviewer"] == part.reviewer
        }
        if part.reviewer == "code" or not asked:
            result = {
                "part": part.key,
                "block": part.block,
                "reviewer": part.reviewer,
                "levels": {},
                "issues": [],
                "checklist": {},
                "previous": {},
                "readings": {},
            }
            return own_scores, lambda: (result, [])
        if (
            prior
            and part.key in prior_parts
            and not previous
            and not any(view.read.section_of(s) in part.sections or s in locs for s in changed)
        ):
            # Nothing changed here and nothing was open: the last reading stands.
            kept = {**prior_parts[part.key], "kept": True}
            return own_scores, lambda: (kept, [])
        task = {
            "block": part.block,
            "reviewer": part.reviewer,
            "title": block.title,
            "criteria": [
                {"criterion": c.criterion_id, "weight": c.weight, "check": c.check}
                for c in block.criteria
                if c.criterion_id in asked
            ],
            "critical_gates": list(block.gates),
            "part": view.text(part),
            "code_scored": {c: s.as_json() for c, s in own_scores.items()},
            "code_findings": sorted(
                {p for sec in part.sections for p in failing_by_section.get(sec, set())}
            ),
            "checklist_code": {
                k: a.as_json() for k, a in answers.items() if rubrics.ITEMS[k].block == part.block
            },
            "checklist": [{"item": i, "text": rubrics.ITEMS[i].text} for i in items],
            "statements": statements_brief(
                {
                    k: v
                    for k, v in frame.statements.items()
                    if any(k in read.carries.get(s, []) for s in locs)
                }
            ),
            "ledger": writing_ledger(frame),
            "editor_notes": desk.notes,
            "cards_missing": not frame.cards,
        }
        if part.reviewer in ("method", "evidence"):
            task["study"] = study
            task["design_checks"] = desk.design
        if part.reviewer == "method":
            task["reporting_checklist"] = [r.as_json() for r in checklist_rows]
        if part.reviewer == "evidence":
            task["sources"] = sources_brief(frame.sources + frame.candidates)
        if part.reviewer == "writing" and (
            bank := bank_writing.review_brief(ctx, paper, part.sections, bank_checks)
        ):
            task["bank"] = bank
        if part.reviewer == "writing":
            task["measures"] = measures
            task["reader"] = story.get("reader", {})
            task["glossary"] = glossary(pkg)["terms"]
        if previous:
            task["previous"] = [
                {
                    "issue_id": iid,
                    "locator": i["locator"],
                    "quote": i["quote"],
                    "problem": i["problem"],
                    "severity": i["severity"],
                    "response": i["response"],
                    "changed": sorted(s for s in changed if s.startswith(i["locator"])),
                }
                for iid, i in previous.items()
            ]
        return own_scores, lambda: read_part(
            ctx, part, round_, task, asked, items, previous, view, known, before
        )

    # D. The parts against each other: read from the paper alone, so at once with the parts.
    cross_asked = [
        c.criterion_id for c in rubrics.CROSS.criteria if c.criterion_id != "numeric_consistency"
    ]
    numeric = rubrics.scored(
        {
            "each result is printed in full once (said_once)": rubrics._gate(gates, "said_once"),
            "every value is a mark of the record (values)": rubrics._gate(gates, "values"),
        }
    )
    all_locators = paper.locators() | {"keywords"}
    cross_checks = [0]

    def cross_check(out: BlockReview, _final: bool) -> list[str]:
        cross_checks[0] += 1
        return block_problems(
            out,
            cross_asked,
            [],
            {},
            all_locators,
            known,
            read,
            lambda loc: view.unchanged(loc, before),
            quotes=cross_checks[0] == 1,
            called=view.called(),
        )

    def cross_whole(out: BlockReview, last: BlockReview | None) -> list[str]:
        settle(out, cross_asked, [], {}, all_locators, known, read, view.called(), "")
        filled(out, last)
        return []

    topics = [f"⟨{rows[0][0]}⟩ {rows[0][1]}" for rows in read.sentences.values() if rows]

    def across() -> tuple[BlockReview, list[str]]:
        return ask(
            ctx,
            f"cross-{round_}",
            role="review",
            system=CROSS_AUDIT,
            task={
                "kind": "cross",
                "criteria": [
                    {"criterion": c.criterion_id, "weight": c.weight, "check": c.check}
                    for c in rubrics.CROSS.criteria
                    if c.criterion_id in cross_asked
                ],
                "critical_gates": list(rubrics.CROSS.gates),
                "topic_sentences": topics,
                "abstract": read.texts["abstract"],
                "conclusion": view.text(rubrics.Part("conclusion", "evidence", ("conclusion",))),
                "story": story,
                "estimates": writing_ledger(frame),
                "code_scored": {"numeric_consistency": numeric.as_json()},
            },
            schema=BlockReview,
            check=cross_check,
            whole=cross_whole,
        )

    # Each part is read on its own, from what was built for it before any is read: they run at
    # once, and their results are taken in the order of the parts.
    readers = [reader_of(part) for part in parts]
    *read_parts, (cross, cross_left) = side_by_side(
        ctx, [*(reader for _, reader in readers), across]
    )
    for part, (own_scores, _), (result, left) in zip(parts, readers, read_parts, strict=True):
        gaps += left
        for c, s in own_scores.items():
            result["levels"][c] = {"level": s.level, "code": s.as_json()}
        # The measures of a section outside its thresholds hold its clarity below 4.
        over = {s["section_id"] for s in measures.get("sections", []) if not s.get("fits", True)}
        if set(part.sections) & over:
            for c in MEASURED:
                if c in result["levels"] and (result["levels"][c].get("level") or 0) > 3:
                    result["levels"][c]["level"] = 3
                    result["levels"][c]["capped"] = "the section is outside its measures"
        results.append(result)

    gaps += [f"cross-section: {p}" for p in cross_left]
    cross_result = {
        "part": "cross-section",
        "block": "cross-section",
        "reviewer": "cross",
        "levels": {
            lv.criterion: {"level": lv.level, "readings": {"A": lv.model_dump()}}
            for lv in cross.levels
        }
        | {"numeric_consistency": {"level": numeric.level, "code": numeric.as_json()}},
        "issues": [i.model_dump() for i in cross.issues],
        "checklist": {},
        "previous": {},
    }

    # G. Every issue, routed.
    raised_before = {(i["locator"], i["problem"]) for i in prior_issues.values()}
    new: list[dict] = []
    for r in [*results, cross_result]:
        for n, i in enumerate(r["issues"], start=1):
            if r.get("kept"):
                break
            iid = f"{r['reviewer']}-{round_}-{r['block']}-{n}"
            quote_ok = i["quote"].strip().lower() == editor.ABSENT or editor.quote_found(
                editor.DeskEvidence(locator=i["locator"], quote=i["quote"]), read
            )
            refs = list(dict.fromkeys([*i.get("evidence_refs", []), i["locator"]]))
            issue = _issue(
                iid,
                r["reviewer"],
                r["block"],
                **{
                    k: i[k]
                    for k in (
                        "locator",
                        "quote",
                        "criterion",
                        "severity",
                        "problem_kind",
                        "problem",
                        "fix",
                        "category",
                        "needs",
                        "needs_field",
                    )
                },
                evidence_refs=refs,
            )
            if not quote_ok:
                issue["dropped"] = "unverified-quote"
            elif (issue["locator"], issue["problem"]) in raised_before:
                # Raised in an earlier round: it is marked there, never counted twice.
                issue["dropped"] = "raised-before"
            elif issue["problem_kind"] == "missing":
                printed = {
                    k for s in read.sentence_ids(issue["locator"]) for k in read.keys.get(s, [])
                } | {
                    st
                    for s in read.sentence_ids(issue["locator"])
                    for st in read.carries.get(s, [])
                }
                wanted = [x for x in refs if x in frame.ledger or x in frame.statements]
                if wanted and set(wanted) <= printed:
                    issue["dropped"] = "absent-but-present"
                elif wanted:
                    issue["verified_by"] = "code"
            new.append(issue)
        for item_id, a in r.get("checklist", {}).items():
            if a["answer"] == "no" and not r.get("kept"):
                item = rubrics.ITEMS.get(item_id)
                if item is None:
                    continue
                new.append(
                    _issue(
                        f"{r['reviewer']}-{round_}-{item_id}",
                        r["reviewer"],
                        r["block"],
                        locator=a["locator"]
                        if a["locator"] in paper.locators()
                        else _home(r["part"], paper),
                        severity="major",
                        problem=f"Checklist {item_id} not met: {item.text}. {a.get('note', '')}",
                        evidence_refs=[item_id],
                    )
                )
    dropped = [i for i in new if i.get("dropped")]
    new = [i for i in new if not i.get("dropped")]

    # The writing reviewer's critical issues go to the part's specialist, never down unseen.
    escalated = [i for i in new if i["reviewer"] == "writing" and i["severity"] == "critical"]
    for i in escalated:
        i["severity"], i["escalated_from"] = "major", "writing"
        sec = read.section_of(i["locator"]) or ""
        if failing_by_section.get(sec) and any(i["locator"] in p for p in failing_by_section[sec]):
            i["severity"], i["verified_by"] = "critical", "code"
    pending = [i for i in escalated if i["verified_by"] != "code"]
    for specialist in ("method", "evidence"):
        mine = [
            i
            for i in pending
            if SPECIALIST.get(read.section_of(i["locator"]) or "", "evidence") == specialist
        ]
        if not mine:
            continue
        ids = {i["issue_id"] for i in mine}
        ruling, left = ask(
            ctx,
            f"escalate-{round_}-{specialist}",
            role=ctx.settings.reviewer_model_roles.get(specialist, "review"),
            system=ESCALATE,
            task={
                "kind": "escalate",
                "reviewer": specialist,
                "issues": [
                    {k: i[k] for k in ("issue_id", "locator", "quote", "problem", "fix")}
                    for i in mine
                ],
                "part": "\n".join(
                    f"⟨{s}⟩ {read.texts[s]}" for i in mine for s in read.sentence_ids(i["locator"])
                ),
            },
            schema=Escalation,
            check=lambda o, _f, ids=ids: [
                f"rule on {x}" for x in ids if x not in {r.issue_id for r in o.rulings}
            ],
        )
        gaps += [f"escalation: {p}" for p in left]
        for r in ruling.rulings:
            for i in mine:
                if i["issue_id"] == r.issue_id:
                    i["severity"] = r.severity
                    i["history"].append({"round": round_, "escalated": r.model_dump()})

    # A new issue on text that did not change is checked before it counts.
    late_confirmed = 0
    if prior:
        to_rule: list[dict] = []
        for i in new:
            if not view.unchanged(i["locator"], before):
                continue
            i["late"] = True
            if RANK.get(i["severity"], 2) > 1:
                continue
            sec = read.section_of(i["locator"]) or i["locator"]
            if any(i["locator"] in p or sec in p for p in failing_by_section.get(sec, set())):
                i["verified_by"] = "code"
                late_confirmed += 1
                continue
            to_rule.append(i)

        def ruled(i: dict) -> tuple[LateRuling, list[str]]:
            return ask(
                ctx,
                f"late-{round_}-{i['issue_id']}",
                role="review",
                system=ADJUDICATE_LATE,
                task={
                    "kind": "late",
                    "issue": {k: i[k] for k in ("locator", "quote", "problem", "severity")},
                    "part": "\n".join(
                        f"⟨{s}⟩ {read.texts[s]}" for s in read.sentence_ids(i["locator"])
                    )
                    or read.texts.get(i["locator"], ""),
                    "study": study,
                },
                schema=LateRuling,
                check=lambda o, _f: (
                    ["give the severity it holds at"] if o.holds and o.severity is None else []
                ),
            )

        # Each late issue is ruled on alone, from its own place in the text: they run at once.
        rulings = side_by_side(ctx, [lambda i=i: ruled(i) for i in to_rule])
        for i, (ruling, left) in zip(to_rule, rulings, strict=True):
            gaps += [f"late issue: {p}" for p in left]
            if ruling.holds:
                i["severity"] = ruling.severity or i["severity"]
                late_confirmed += 1
            else:
                i["severity"] = "minor"
                i["notes"].append("late-unconfirmed")
            i["history"].append({"round": round_, "late": ruling.model_dump()})

    # E. The issues of the last round, as their reviewers now mark them.
    carried_over: list[dict] = []
    marks = {k: v for r in results for k, v in r.get("previous", {}).items()}
    for iid, old in prior_issues.items():
        issue = {**old, "history": list(old.get("history", []))}
        if issue["reviewer"] in ("code", "editor"):
            continue  # code and the editor's letter give theirs afresh every round
        if issue["settled"]:
            carried_over.append(issue)
            continue
        mark = marks.get(iid)
        response = responses.get(iid, {})
        if mark is None:
            carried_over.append(issue)
            continue
        status = mark["status"]
        if status == "rebuttal_accepted" and RANK.get(issue["severity"], 2) <= 1:
            # The rebuttal holds only when an adjudicator who did not see the reviewer's verdict
            # finds the authors' quoted evidence answers the very problem raised.
            span = response.get("support_span", "")
            ref = response.get("evidence_ref", "")
            ref_text = (
                read.texts.get(ref)
                or (frame.statements[ref].text if ref in frame.statements else "")
                or ledger_line(frame.evidence, ref)
            )
            if not span or editor.normal(span) not in editor.normal(ref_text):
                status = "rebuttal_rejected"
                issue["notes"].append("the rebuttal's evidence does not stand at its ref")
            else:
                ruling, left = ask(
                    ctx,
                    f"rebuttal-{round_}-{iid}",
                    role="review",
                    system=ADJUDICATE_REBUTTAL,
                    task={
                        "kind": "rebuttal",
                        "issue": {k: issue[k] for k in ("locator", "quote", "problem")},
                        "evidence": {"ref": ref, "span": span, "text": ref_text},
                        "response": response.get("note", ""),
                        "text": read.texts.get(issue["locator"], ""),
                    },
                    schema=RebuttalRuling,
                    check=lambda o, _f: [],
                )
                gaps += [f"rebuttal {iid}: {p}" for p in left]
                issue["history"].append({"round": round_, "rebuttal": ruling.model_dump()})
                if ruling.ruling != "refutes":
                    status = "rebuttal_rejected"
                else:
                    issue["needs_human"] = True
        issue["history"].append({"round": round_, "status": status, "response": response})
        issue["status"] = status
        issue["settled"] = status in ("resolved", "rebuttal_accepted")
        carried_over.append(issue)
    for i in [*code, *new]:
        i["route"] = route_of(i, frame, read)
    comments = [*code, *editor_issues(desk), *carried_over, *new]
    for i in comments:
        i.setdefault("route", "revision")
        i["decision_class"] = decision_class(i)

    # F. Conflicting advice goes to the researcher.
    decisions = []
    settled_now: set[str] = set()
    reviewed = [c for c in new if c["reviewer"] not in ("code", "editor")]
    if len({c["reviewer"] for c in reviewed}) > 1:
        ids = {c["comment_id"] for c in reviewed}
        found, _ = ask(
            ctx,
            f"disagree-{round_}",
            role="review",
            system=DISAGREE,
            task={
                "kind": "disagree",
                "comments": [
                    {
                        k: c[k]
                        for k in (
                            "comment_id",
                            "reviewer",
                            "locator",
                            "severity",
                            "issue",
                            "suggestion",
                        )
                    }
                    for c in reviewed
                ],
            },
            schema=ConflictsOut,
            check=lambda o, final: [
                f"unknown comment {x}" for c in o.conflicts for x in (c.a, c.b) if x not in ids
            ],
        )
        by_id = {c["comment_id"]: c for c in reviewed}
        pairs = [x for x in found.conflicts if x.a in by_id and x.b in by_id]
        for n, group in enumerate(same_disagreement(pairs, by_id)):
            c = group[0]
            strict, other = (c.a, c.b) if c.stricter == "a" else (c.b, c.a)
            more = f" (with {len(group) - 1} more of its comments on it)" if len(group) > 1 else ""
            if n < DESK_ASKS_LEFT - desk.asked:
                answer = ctx.ask(
                    f"Two reviewers disagree on {c.point}. Whose advice do you take?",
                    [
                        AskOption(
                            id="strict",
                            label=f"{by_id[strict]['reviewer']}: {by_id[strict]['issue']}{more}",
                        ),
                        AskOption(
                            id="lenient",
                            label=f"{by_id[other]['reviewer']}: {by_id[other]['issue']}",
                        ),
                    ],
                    "strict",
                    "The stricter advice is the safer test; both reports are kept either way.",
                )
                choice, by = answer.option_id, answer.by
                said = (getattr(answer, "text", "") or "").strip()
            else:
                choice = ctx.assume(
                    f"Whose advice on {c.point}?",
                    ["strict", "lenient"],
                    "strict",
                    "only three questions per stage",
                )
                by, said = "agent", ""
            if choice not in ("strict", "lenient"):
                # The researcher's own answer replaces both pieces of advice and is what the
                # revision does, where the two reviewers put it (v143: "keep the question and
                # state the absolute performance" was read as the lenient reviewer's and lost).
                for x in group:
                    settled_now |= {x.a, x.b}
                comments += researcher_directives(
                    f"{round_}-{n + 1}",
                    c.point,
                    said,
                    [by_id[y]["locator"] for y in (strict, other)],
                )
                decisions.append({"stop": "K14", "point": c.point, "taken": "researcher", "by": by})
                continue
            # The answer holds for every pair of the one disagreement.
            for x in group:
                stricter, lenient = (x.a, x.b) if x.stricter == "a" else (x.b, x.a)
                settled_now.add(lenient if choice == "strict" else stricter)
                decisions.append(
                    {
                        "stop": "K14",
                        "point": x.point,
                        "taken": stricter if choice == "strict" else lenient,
                        "by": by,
                    }
                )
    for c in comments:
        if c["comment_id"] in settled_now:
            c["settled"] = True

    # H. The state of each part, and the recommendation.
    backlog = sorted(comments, key=lambda c: (c["settled"], RANK.get(c["severity"], 2)))
    states: dict[str, str] = {}
    table = []
    for r in results:
        locs = view.locators(
            rubrics.Part(r["block"], r["reviewer"], tuple(r["part"].split("@")[1].split("+")))
        )
        sections = r["part"].split("@")[1].split("+")
        open_here = [
            i
            for i in backlog
            if not i["settled"] and (i["locator"] in locs or i["locator"] in sections)
        ]
        failing = {p for s in sections for p in failing_by_section.get(s, set())}
        code_zero = any(e.get("code") and e.get("level") == 0 for e in r["levels"].values())
        state = part_state(r, open_here, failing, code_zero)
        states[r["part"]] = state
        table.append(
            {
                "part": r["part"],
                "block": r["block"],
                "reviewer": r["reviewer"],
                "state": state,
                "score": score_of(r["levels"], rubrics.RUBRICS[r["block"]]),
                "levels": {c: e.get("level") for c, e in r["levels"].items()},
                "kept": bool(r.get("kept")),
            }
        )
    pairs = [
        (e["readings"]["A"]["level"], e["readings"]["B"]["level"])
        for r in results
        for e in r["levels"].values()
        if len(e.get("readings", {})) == 2
    ]
    adjudicated = sum("adjudicated" in e for r in results for e in r["levels"].values())
    recommendation_ = recommendation(states, results, backlog)
    open_ = [i for i in backlog if not i["settled"]]
    scorecard = {
        "round": round_,
        "parts": table,
        "cross_section": {
            "score": score_of(cross_result["levels"], rubrics.CROSS),
            "levels": {c: e.get("level") for c, e in cross_result["levels"].items()},
        },
        "recommendation": recommendation_,
        "author_items": {
            s: sum(i["route"] == "author" and i["severity"] == s for i in open_)
            for s in ("critical", "major", "minor")
        },
        "checklist": {k: a.as_json() for k, a in answers.items()}
        | {k: {**v, "by": "reviewer"} for r in results for k, v in r.get("checklist", {}).items()},
        "kappa": weighted_kappa(pairs),
        "adjudicated_share": round(adjudicated / max(len(pairs), 1), 3),
        "late_confirmed": late_confirmed,
        "dropped": [
            {k: i[k] for k in ("issue_id", "locator", "quote", "dropped")} for i in dropped
        ],
        "states": {
            s: sum(v == s for v in states.values())
            for s in ("PASS", "REVISE", "BLOCKED", "CRITICAL_FAIL")
        },
    }
    memory["rounds"].append(
        {
            "round": round_,
            "paper": paper.model_dump(mode="json"),
            "parts": results,
            "issues": backlog,
            "decisions": decisions,
        }
    )
    # Every round's decisions stay on record: a later round's review replaces this one's output.
    decisions = [d for r in memory["rounds"] for d in r.get("decisions", [])]
    feedback.save(ctx, MEMORY, memory)
    findings = [_finding(c) for c in backlog]
    # A critical issue the researcher chose not to take is kept in the backlog, not published.
    published = [f for f in findings if f.open or f.severity != Severity.blocking]
    passed = not any(f.severity == Severity.blocking for f in published)
    plain = markdown(
        paper,
        frame.ledger,
        frame.sources,
        tables(frame.evidence),
        figure_titles(frame),
        polish=frame.polish,
    )
    ctx.publish_review_blocking(round_, (REVIEWED, SCHEMA, plain), published, passed)
    stage_event(
        ctx,
        "reviewed",
        {
            "round": round_,
            "passed": passed,
            **{
                s: sum(c["severity"] == s and not c["settled"] for c in backlog)
                for s in ("critical", "major", "minor")
            },
            "recommendation": recommendation_,
            "sections": scorecard["states"],
        },
        summary=f"Review round {round_}: {recommendation_}"
        + ("" if not passed else ", nothing blocking"),
    )
    return StepResult(
        outputs={
            **desk.outputs,
            REVIEWER_REPORTS: {
                "round": round_,
                "reports": {r["part"]: r for r in results} | {"cross-section": cross_result},
            },
            ISSUES: {"round": round_, "issues": backlog},
            SCORECARD: scorecard,
            PAPER_JSON: paper.model_dump(mode="json"),
            DECISIONS: {"decisions": decisions},
        },
        review_complete=passed,
        gaps=gaps,
    )


def weighted_kappa(pairs: list[tuple[int, int]], k: int = 5) -> float | None:
    """Quadratic-weighted kappa between the two readings, over every criterion both scored."""
    if len(pairs) < 2:
        return None
    n = len(pairs)
    observed = [[0.0] * k for _ in range(k)]
    for a, b in pairs:
        observed[a][b] += 1 / n
    ra = [sum(row) for row in observed]
    rb = [sum(observed[i][j] for i in range(k)) for j in range(k)]
    w = [[((i - j) ** 2) / ((k - 1) ** 2) for j in range(k)] for i in range(k)]
    num = sum(w[i][j] * observed[i][j] for i in range(k) for j in range(k))
    den = sum(w[i][j] * ra[i] * rb[j] for i in range(k) for j in range(k))
    return round(1 - num / den, 3) if den else 1.0
