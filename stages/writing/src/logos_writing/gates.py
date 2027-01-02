"""The shared checks of a finished paper: one list that the sign-off, the readiness and (later) the
desk and the reviewers all read, so that "is the paper broken?" has one answer.

A gate is ``fatal`` when a failure means the text is wrong and must go back, or ``ready_only`` when
it only keeps the paper from being submission-ready (it waits on a person or on a later stage).
A gate whose check is not built yet says so: it never passes, so the paper cannot be ``ready``
on a check that did not run, and it is never a blocker, so no revision is spent on it. A gate
whose check runs but does not yet cover everything it names is ``partial``: clean so far, still
not a pass.
"""

from __future__ import annotations

import difflib
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Literal

from logos_writing.blueprint import Skeleton, written_skeleton_problems
from logos_writing.limit_weighing import aside_problems
from logos_writing.package.overlap import copied, overlaps
from logos_writing.paper import (
    Frame,
    Paper,
    WrittenSection,
    abstract_side_problems,
    abstract_verdict_problems,
    citing_problems,
    code_scales,
    exhibit_claim_problems,
    exploratory_keys,
    exploratory_label_problems,
    free_cite_problems,
    free_read,
    free_sections,
    free_shape_problems,
    paper_said_once_problems,
    said_on_condition,
    unmet_obligations,
    unmet_words,
)
from logos_writing.render import cited_keys
from logos_writing.sources import Source
from logos_writing.style import sentence_style_problems, words
from logos_writing.synthesis import comparison_problems
from logos_writing.tokens import scale_problems, token_keys, value_list_problems
from logos_writing.verbalize import SUPPLEMENTARY, core_problems

Level = Literal["fatal", "ready_only"]
Status = Literal["passed", "partial", "failed", "not_built"]
Owner = Literal["system", "author", "researcher", "experiment"]


@dataclass
class GateResult:
    gate: str
    title: str
    level: Level
    status: Status
    owner: Owner
    #: Where a failure is fixed: the stage that writes or plans what failed.
    fix_at: str | None = None
    problems: list[str] = field(default_factory=list)
    #: Why a ``partial`` or ``not_built`` gate is not a pass yet.
    note: str = ""

    @property
    def passed(self) -> bool:
        return self.status == "passed"

    def as_json(self) -> dict:
        return {
            "gate": self.gate,
            "title": self.title,
            "level": self.level,
            "status": self.status,
            "owner": self.owner,
            "fix_at": self.fix_at,
            "problems": self.problems,
            "note": self.note,
        }


@dataclass
class Signature:
    """The researcher's answer at the sign gate, as the run recorded it."""

    action: str
    actor: str
    at: str = ""

    @property
    def signed(self) -> bool:
        return self.action == "approve" and self.actor == "user"


def _result(
    gate: str,
    title: str,
    level: Level,
    owner: Owner,
    problems: list[str],
    *,
    fix_at: str | None = None,
    complete: bool = True,
    note: str = "",
) -> GateResult:
    if problems:
        status: Status = "failed"
    else:
        status = "passed" if complete else "partial"
    return GateResult(gate, title, level, status, owner, fix_at, problems, note)


def _not_built(gate: str, title: str, level: Level, owner: Owner, note: str) -> GateResult:
    return GateResult(gate, title, level, "not_built", owner, None, [], note)


def look_alikes(cited: list[Source], quarantined: list[Source]) -> list[str]:
    """A cited source whose title is close to a quarantined reference: a look-alike replacement."""
    out = []
    for q in quarantined:
        for s in cited:
            if difflib.SequenceMatcher(None, s.title.lower(), q.citation.lower()).ratio() > 0.85:
                out.append(f"{s.key} looks like the quarantined {q.citation}")
    return out


def length_problems(paper: Paper, frame: Frame) -> list[str]:
    """The paper's length against the profile, with the counts: the gate on the paper put
    together says it once."""
    low, high = frame.profile.total_words
    body = sum(words(p.text) for s in paper.sections for p in s.paragraphs)
    short, long_ = frame.profile.abstract_words
    abstract = words(paper.abstract)
    out = []
    if not low * 0.8 <= body <= high * 1.2:
        out.append(f"the body has {body} words; the profile expects {low}-{high}")
    if not short <= abstract <= long_:
        out.append(f"the abstract has {abstract} words; the profile expects {short}-{long_}")
    return out


def length_sides(paper: Paper, frame: Frame) -> list[str]:
    """``length_problems`` by the side of the range alone, without the counts: what a section or
    a change is held to while the paper is being written. A paper without its later sections is
    short of the whole paper's range, so a count told every section that it broke the paper's
    length whatever it wrote (C01: every section of the run held "the body has 1656 words" as its
    hard fault); by side, only what moves the paper out of the range is a fault of its own."""
    low, high = frame.profile.total_words
    body = sum(words(p.text) for s in paper.sections for p in s.paragraphs)
    out = []
    if body < low * 0.8:
        out.append(f"the body is under the profile's {low}-{high} words")
    elif body > high * 1.2:
        out.append(f"the body is over the profile's {low}-{high} words")
    out += abstract_side_problems(paper.abstract, frame)
    return out


def exhibit_problems(paper: Paper, exhibits: Iterable[str]) -> list[str]:
    named = {k for _, t in paper.texts() for k, _ in token_keys(t)}
    body = " ".join(t for _, t in paper.texts())
    return [f"{k} is never named in the text" for k in exhibits if k not in named] + [
        f"Supplementary Table {k} is never named in the text"
        for k in SUPPLEMENTARY
        if paper.section("methods") is not None and f"Supplementary Table {k}" not in body
    ]


def obligation_problems(paper: Paper, frame: Frame) -> list[str]:
    """The obligations of the evidence the paper does not meet, and the abstract's verdicts."""
    return [unmet_words(o) for o in unmet_obligations(paper, frame)] + abstract_verdict_problems(
        paper.abstract, frame
    )


def move_problems(paper: Paper, skeletons: Iterable[Skeleton]) -> list[str]:
    """Where the written sections leave the frame code built for them."""
    return [
        f"{sk.section_id}: {p}"
        for sk in skeletons
        if paper.section(sk.section_id) is not None
        for p in written_skeleton_problems(paper.section(sk.section_id), sk)
    ]


def content_problems(
    paper: Paper,
    frame: Frame,
    *,
    exhibits: Iterable[str],
    core: dict[str, WrittenSection],
    skeletons: Iterable[Skeleton] = (),
    structure: Iterable[str] = (),
    cache: dict | None = None,
) -> dict[str, list[str]]:
    """What the text itself breaks, by the fatal gate that checks it: the checks a change to the
    text must leave no worse, whichever step makes it. ``structure``: where the story of the
    paper breaks, as ``structure_problems`` finds it; ``cache``: the checks of each sentence
    already made, kept by the caller that checks one paper many times over."""
    values, strength, style, citing = [], [], [], []
    for where, text in (("title", paper.title), ("abstract", paper.abstract)):
        values += frame.text_problems(where, text)
    located = [
        (f"{p.paragraph_id}.s{n}", s, p, n)
        for sec in paper.sections
        for p in sec.paragraphs
        for n, s in enumerate(p.sentences, start=1)
    ]
    for sid, s, para, n in located:
        if frame.trusted(s):
            continue  # checked as a whole by the core-sentence gate
        key = (sid, s.text, tuple(s.statements), s.role, s.origin)
        if cache is not None and key in cache:
            own, listed, styled, strong, cites = cache[key]
        else:
            own = frame.text_problems(sid, s.text, statements=s.statements)
            listed = [f"{sid}: {p}" for p in value_list_problems(s.text, frame.ledger)]
            styled = [f"{sid}: {p}" for p in sentence_style_problems(s.text)]
            cites = [f"{sid}: {p}" for p in citing_problems(s.text, frame)]
            strong = [p for p in frame.sentence_problems(sid, s) if p not in own + styled + cites]
            if cache is not None:
                cache[key] = (own, listed, styled, strong, cites)
        # The condition of an implication is said once in the paragraph that carries it.
        values += free_read(said_on_condition(own, para, n), para) + listed
        style += styled
        strength += said_on_condition(strong, para, n)
        citing += cites
    values += scale_problems(paper.texts(), code_scales(paper, frame))
    strength += placement_problems(paper, frame)
    exploratory = exploratory_keys(frame.evidence)
    for sec in paper.sections:
        for p in sec.paragraphs:
            strength += exploratory_label_problems(p, frame, exploratory)
    # A section written free keeps without a plan what a plan otherwise keeps: its paragraphs
    # develop their points, a verdict is said once, a label only once given, a study's mark
    # where the study is named or a statement resting on it is said.
    free = sorted(free_sections(paper))
    shape = [p for sid in free for p in free_shape_problems(paper, sid, frame)]
    citing += [
        f"{sid}: {p}"
        for sid in free
        for p in free_cite_problems(paper.section(sid).paragraphs, frame)
    ]
    return {
        "structure": list(structure) + shape,
        "sections": [
            f"required section missing: {s.section_id}"
            for s in frame.profile.sections
            if s.required and paper.section(s.section_id) is None
        ],
        # The frame code built for a section's paragraphs is the plan's: a section written free
        # is divided by its writer, in the order of the bank's moves.
        "moves": move_problems(paper, [sk for sk in skeletons if sk.section_id not in free]),
        "values": values,
        "claim_strength": strength,
        "length": length_problems(paper, frame),
        "obligations": obligation_problems(paper, frame),
        "exhibits": exhibit_problems(paper, exhibits)
        + exhibit_claim_problems(paper, frame)
        + aside_problems(
            "limitations",
            [t for where, t in paper.texts() if where.startswith("limitations")],
            frame.aside,
        )
        + prior_table_problems(paper, frame),
        "said_once": paper_said_once_problems(paper, frame),
        "core_sentences": core_problems(paper.sections, core),
        "style_rules": style,
        "citations": citing + synthesis_problems(paper, frame),
    }


def prior_pointer(frame: Frame) -> str:
    """What the Discussion says of the table that sets the prior studies beside this one, in
    code's words where its writer names the table nowhere: it holds more studies than the
    paragraph may cite, so none of them is "these"."""
    return f"{frame.prior_tables[0]['name']} sets prior studies beside this one."


def prior_table_problems(paper: Paper, frame: Frame) -> list[str]:
    """A Discussion written free that sets this study beside prior studies points the reader to
    the supplementary table that does so, unless another section has: nothing else names it.
    Told to its writer once as a suggestion, the pointer went with the next answer and nothing
    asked for it again (COIL run fef1934e)."""
    disc = paper.section("discussion")
    compares = any(
        s.type == "comparison" and s.status != "blocked" for s in frame.statements.values()
    )
    if not (compares and frame.prior_tables and disc and disc.paragraphs):
        return []
    if "discussion" not in free_sections(paper):
        return []
    if any(t["name"] in text for t in frame.prior_tables for _, text in paper.texts()):
        return []
    first = frame.prior_tables[0]
    return [
        f"discussion: point the reader to {first['name']} ({first['holds'].lower()}) where the "
        f"section sets this study beside prior studies, as “({first['name']})”"
    ]


def synthesis_problems(paper: Paper, frame: Frame) -> list[str]:
    """The Discussion's comparisons with prior studies, held to the synthesis plan."""
    disc = paper.section("discussion")
    sentences = [
        (f"{p.paragraph_id}.s{n}", x.role, x.text)
        for p in (disc.paragraphs if disc else [])
        for n, x in enumerate(p.sentences, start=1)
    ]
    return comparison_problems(sentences, frame.synthesis, frame.atoms, frame.card_keys)


#: What a Results sentence may carry: what was found and what the record states. What the
#: findings mean is the Discussion's (the profile's Results: "No interpretation").
RESULTS_CARRY = ("finding", "note", "hypothesis", "assumption")


def placement_problems(paper: Paper, frame: Frame) -> list[str]:
    """A Results sentence that carries a claim, a warrant or an answer to a reader: an
    interpretation where the paper reports."""
    results = paper.section("results")
    out = []
    for p in results.paragraphs if results else []:
        for n, x in enumerate(p.sentences, start=1):
            told = [
                st
                for st in x.statements
                if st in frame.statements and frame.statements[st].type not in RESULTS_CARRY
            ]
            if told and not frame.trusted(x):
                out.append(
                    f"{p.paragraph_id}.s{n}: Results report; what {', '.join(told)} claims "
                    "goes to the Discussion"
                )
    return out


def evaluate(
    paper: Paper,
    frame: Frame,
    *,
    exhibits: Iterable[str],
    sources: list[Source],
    cards: bool,
    placeholders: list[str],
    blockers: list[str],
    signature: Signature | None,
    core: dict[str, WrittenSection],
    verifier: dict | None,
    skeletons: Iterable[Skeleton] = (),
    conflicts: Iterable[str] = (),
    changes: Iterable[str] = (),
    structure: Iterable[str] = (),
    unapproved: Iterable[str] = (),
    contradictions: Iterable[str] = (),
    editor: tuple[Owner, list[str]] | None = None,
    undecided: Iterable[str] = (),
    reporting: Iterable[str] | None = None,
    approvers: tuple[int, int] = (1, 1),
    document: Iterable[str] | None = None,
) -> list[GateResult]:
    """Every gate of the paper, in a fixed order. ``exhibits``: the figure and table keys the
    paper must name; ``sources``: every reference given, verified or not; ``cards``: whether the
    literature cards reached the run; ``placeholders``: what the authors still have to complete;
    ``blockers``: the open blockers other than failed gates (from ``open_blockers``);
    ``signature``: the answer at the sign gate, None when it was never asked; ``core``: the
    sections code writes, as it writes them now; ``verifier``: the verifier's report, None when it
    did not run; ``skeletons``: the frame code built for each planned section; ``conflicts``:
    values of the package that contradict each other, which only the experiment can settle;
    ``changes``: claims the record has no evidence for, which only the experiment can supply;
    ``structure``: where the story of the written paper breaks (``structure_problems``);
    ``unapproved``: the checkpoints the researcher has not approved (``open_checkpoints``);
    ``contradictions``: where two code-written sentences disagree, which no writer can fix;
    ``editor``: who acts and why, when the editor held the paper back from the reviewers (None
    before the editor read it, or when the screen is off); ``undecided``: the major review issues
    the researcher signed without deciding, which leave the paper unsigned; ``reporting``: the
    reporting-checklist items the record could answer that the paper leaves out (None when the
    checklist was not filled); ``approvers``: how many different people signed, and how many
    must; ``document``: what the last check of the printed document finds, one part against
    another (``document.document_problems``; None when it was not read)."""
    found = content_problems(
        paper, frame, exhibits=exhibits, core=core, skeletons=skeletons, structure=structure
    )
    by_key = {s.key: s for s in frame.sources}
    cited = [by_key[k] for k in cited_keys(paper) if k in by_key]
    quarantined = [s for s in sources if s.status != "verified"]
    if signature is None:
        unsigned = ["awaiting the researcher's sign-off"]
    elif signature.signed:
        unsigned = []
    elif signature.actor != "user":
        unsigned = ["the sign-off was answered by the system; only the researcher can sign"]
    else:
        unsigned = ["the researcher did not sign the manuscript"]
    signed_by, needed = approvers
    if signature is not None and signature.signed and signed_by < needed:
        unsigned = [f"signed by {signed_by} of the {needed} people who must sign"]
    undecided = list(undecided)
    if undecided and not unsigned:
        unsigned = [
            f"signed with {len(undecided)} major review issue"
            f"{'s' if len(undecided) != 1 else ''} undecided ({', '.join(undecided[:5])}): "
            "decide each one, even to leave it open"
        ]
    return [
        _result(
            "source_data",
            "The experiment result package agrees with itself",
            "fatal",
            "author",
            list(conflicts),
        ),
        _result(
            "research_changes",
            "Every claim rests on evidence in the record",
            "fatal",
            "experiment",
            list(changes),
        ),
        _result(
            "self_consistent",
            "No two code-written sentences contradict each other",
            "fatal",
            "system",
            list(contradictions),
        ),
        _result(
            "checkpoints",
            "The researcher approved the argument plan, the story, the sections, the paragraphs "
            "and the sentences",
            "ready_only",
            "researcher",
            list(unapproved),
        ),
        _result(
            "structure",
            "The paper closes on the problem it opens with, and each paragraph's point is where "
            "its shape puts it",
            "fatal",
            "system",
            found["structure"],
            fix_at="revision",
        ),
        _result(
            "sections",
            "Every required section is there",
            "fatal",
            "system",
            found["sections"],
            fix_at="contracts",
        ),
        _result(
            "moves",
            "Every move of a section has a paragraph that can be written",
            "fatal",
            "system",
            found["moves"],
            fix_at="contracts",
            complete=False,
            note="the skeleton fixes Results, the Introduction, the Discussion's opening and the "
            "Conclusion; the Limitations and the rest of the Discussion are not fixed yet",
        ),
        _result(
            "methods_core",
            "Methods has every core slot, written by code",
            "fatal",
            "system",
            [] if "methods" in core and paper.section("methods") else ["Methods is missing"],
            fix_at="draft",
        ),
        *(
            [
                _result(
                    "document",
                    "The parts of the printed document agree with each other, and each page "
                    "holds what is set on it",
                    "fatal",
                    "system",
                    list(document),
                    fix_at="draft",
                )
            ]
            if document is not None
            else []
        ),
        _result(
            "values",
            "No typed number and no broken mark",
            "fatal",
            "system",
            found["values"],
            fix_at="draft",
            complete=False,
            note="the role of each mark is not checked yet",
        ),
        _result(
            "claim_strength",
            "No sentence claims more than its statements allow",
            "fatal",
            "system",
            found["claim_strength"],
            fix_at="draft",
            complete=False,
            note="checked by wording rules; the verifier's own check is its separate gate",
        ),
        _result(
            "length",
            "Body and abstract length within the profile",
            "fatal",
            "system",
            found["length"],
            fix_at="draft",
        ),
        _result(
            "obligations",
            "Every obligation of the evidence is met",
            "fatal",
            "system",
            found["obligations"],
            fix_at="evaluate",
        ),
        _result(
            "exhibits",
            "Every figure and table is named in the text, first by a claim",
            "fatal",
            "system",
            found["exhibits"],
            fix_at="draft",
            complete=False,
            note="a sentence that points at a table is not checked against the table's values yet",
        ),
        _result(
            "said_once",
            "Each result is stated in full once, then only named",
            "fatal",
            "system",
            found["said_once"],
            fix_at="draft",
        ),
        _not_built(
            "verified_sentences",
            "Every model-written sentence passed the verifier",
            "fatal",
            "system",
            "the verifier did not run",
        )
        if verifier is None
        else _result(
            "verified_sentences",
            "Every model-written sentence passed the verifier",
            "fatal",
            "system",
            verifier["problems"],
            fix_at="draft",
        ),
        _result(
            "core_sentences",
            "Code-written sentences are unchanged",
            "fatal",
            "system",
            found["core_sentences"],
            fix_at="draft",
        ),
        _result(
            "citations",
            "Every citation names a verified source, no look-alike of a quarantined one, and "
            "says only what the source states",
            "fatal",
            "system",
            look_alikes(cited, quarantined) + found["citations"],
            fix_at="draft",
        ),
        _result(
            "cards",
            "The literature cards reached the run",
            "ready_only",
            "system",
            [] if cards else ["no literature cards reached the run (cards missing)"],
        ),
        _result(
            "placeholders",
            "Everything the authors must complete is completed",
            "ready_only",
            "author",
            [f"to complete: {p}" for p in placeholders],
        ),
        _result(
            "blockers",
            "No open blocker",
            "ready_only",
            "system",
            blockers,
            complete=False,
            note="the section states of the review are not built yet",
        ),
        _result("signature", "Signed by the researcher", "ready_only", "researcher", unsigned),
        _result(
            "editor",
            "The editor sent the manuscript to the reviewers",
            "ready_only",
            editor[0] if editor else "system",
            editor[1] if editor else [],
        ),
        _result(
            "style_rules",
            "Every hard writing rule holds",
            "fatal",
            "system",
            found["style_rules"],
            fix_at="draft",
            complete=False,
            note="only the sentence rules built so far are checked",
        ),
        _not_built(
            "reporting_checklist",
            "No reporting-checklist item the package can answer is missing",
            "fatal",
            "system",
            "the reporting checklist was not filled",
        )
        if reporting is None
        else _result(
            "reporting_checklist",
            "No reporting-checklist item the package can answer is missing",
            "fatal",
            "system",
            list(reporting),
            fix_at="contracts",
        ),
        _result(
            "source_overlap",
            "No sentence copies eight or more words of a source",
            "fatal",
            "system",
            copied(overlaps(paper, list(frame.sources) + list(frame.candidates), frame.terms)),
            fix_at="draft",
            complete=False,
            note="held against each source's abstract; the full texts and card quotes do not "
            "reach the run yet",
        ),
    ]


def open_blockers(gates: list[GateResult] | None, issues: list[dict]) -> list[str]:
    """What still blocks the paper, from one definition: a fatal gate that failed, and a blocking
    issue of any route that no later review settled. ``issues``: the latest review backlog; an
    issue ``covered`` by a placeholder the authors must complete is on their list already.
    A gate that is not built or only partial is not a blocker: it holds the readiness, it does
    not send the paper back."""
    out = [
        f"{g.title}: {p}"
        for g in gates or []
        if g.level == "fatal" and g.status == "failed"
        for p in g.problems
    ]
    out += [
        f"{i['locator']}: {i['issue']} (raised by the {i['reviewer']} reviewer; "
        + (
            "the text there was revised after this review, but no later review checked the change)"
            if i.get("revised")
            else "the text there is unchanged)"
        )
        for i in issues
        if i.get("severity") in ("critical", "blocking")
        and not i.get("settled")
        and not i.get("covered")
    ]
    return out
