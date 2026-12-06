"""The manuscript as one tree: sections, their paragraphs and each paragraph's sentences, every
node with an id of its own. The researcher reviews it level by level (sections, then paragraphs,
then sentences), and the draft is written from it: a sentence carries what its node says.

Each paragraph node names the pattern it follows (the frame the journal profile and the plan
documents give for a section's paragraphs), its shape and where its point sits (Schimel,
*Writing Science*, 11.1-11.2: point-first by default, point-last only where a story builds to
its point), and its place in the paper's OCAR story (4.3).
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict
from typing import Any, Literal

from pydantic import BaseModel, Field

from logos_writing import craft
from logos_writing.blueprint import Skeleton
from logos_writing.paper import (
    TRAILING,
    ParagraphContract,
    Role,
    argues,
    closing_index,
    own_words,
    point_last_allowed,
)
from logos_writing.story import RELATING
from logos_writing.style import FUNCTION_WORDS

Shape = Literal["TS-D", "LD", "LDR", "OCAR"]
Ocar = Literal["opening", "challenge", "action", "resolution"]

#: Shapes that put the point last.
POINT_LAST = ("LDR", "OCAR")
#: Shapes that put the point first.
POINT_FIRST = ("TS-D", "LD")


class TermUse(BaseModel):
    term: str
    #: Where in its sentence the term stands (15.1.1): at the end where it is defined, inside
    #: where readers are reminded of it, at the start once it is known.
    placement: Literal["define", "remind", "known"]


class SentenceNode(BaseModel):
    uid: str
    function: Role
    statements: list[str] = Field(default_factory=list)
    keys: list[str] = Field(default_factory=list)
    cites: list[str] = Field(default_factory=list)
    #: The source sentences it rests on, by span id: its own and those of the statements it
    #: carries.
    spans: list[str] = Field(default_factory=list)
    terms: list[TermUse] = Field(default_factory=list)
    origin: Literal["model", "code", "author"] = "model"  # author: the authors write it
    #: Word policies of kind M or G this sentence is not held to, as the researcher decided.
    detached: list[str] = Field(default_factory=list)


ArgumentRole = Literal[
    "context",
    "problem",
    "point",
    "background",
    "method",
    "reason",
    "evidence",
    "acknowledgment",
    "warrant",
    "limitation",
    "significance",
    "further_research",
]


class ParagraphNode(BaseModel):
    uid: str
    paragraph_id: str  # the id the draft and every later step name the paragraph by
    slot: str | None  # the part of the section's skeleton it fills; None for one added between
    pattern: str
    #: What the paragraph does for the argument (The Craft of Research, 13.4, item 4, asks it of
    #: each section); None when it does nothing for it, and the paragraph is cut.
    argument_role: ArgumentRole | None = None
    shape: Shape
    ocar: Ocar | None
    point: str | None  # the statement the paragraph makes its point
    link_in: str | None = None  # the term it picks up from the end of the paragraph before it
    #: The key term the paragraph uses, so the paper's key terms run through it: one its
    #: statements say, else the one its section uses most, given to the writer.
    key_term: str | None = None
    #: The term of its own a hypothesis's group of paragraphs uses beyond the key terms: the
    #: words that set its hypothesis apart from the others, given to the writer.
    group_term: str | None = None
    data: list[str]  # the statements, values and sources it may carry
    job: str
    #: What the reader knows after it that the paper has not yet said.
    adds: str = ""
    moves: list[str]
    obligations: list[str] = Field(default_factory=list)
    needs: list[str] = Field(default_factory=list)
    risk: int = 0
    state: Literal["planned", "author"] = "planned"
    #: The exception a one-sentence paragraph declares (a transition, a declaration, an
    #: enumeration), checked by code.
    single_sentence: str | None = None
    sentences: list[SentenceNode]


class SectionNode(BaseModel):
    uid: str
    template: str  # the profile's section id
    written_by: Literal["model", "code"]
    anchors: list[str]  # the statements and exhibits the section is given
    width: list[str] | None = None  # the key terms of the opening and the resolution
    slots: list[dict[str, Any]] = Field(default_factory=list)  # the skeleton it is planned in
    paragraphs: list[ParagraphNode] = Field(default_factory=list)


class ManuscriptTree(BaseModel):
    erp_snapshot: str
    argument_plan_version: int
    story_version: int
    #: Each edit the researcher makes gives the tree a new version.
    version: int = 1
    sections: list[SectionNode]
    policies: list[dict[str, Any]] = Field(default_factory=list)

    def paragraphs(self) -> list[tuple[SectionNode, ParagraphNode]]:
        return [(s, p) for s in self.sections for p in s.paragraphs]

    def detached(self) -> dict[str, set[str]]:
        """The policies each sentence is not held to, by the id the paper gives it."""
        return {
            f"{p.paragraph_id}.s{n}": set(x.detached)
            for _, p in self.paragraphs()
            for n, x in enumerate(p.sentences, start=1)
            if x.detached
        }


#: The pattern of a paragraph by its section and the skeleton slot it fills.
PATTERN_OF_SLOT = {
    ("introduction", "context"): "PP01",
    ("introduction", "condition"): "PP02",
    ("introduction", "prior studies"): "PP02-N",
    ("introduction", "literature"): "PP02",
    ("introduction", "response"): "PP03",
    ("results", "overview"): "PP09",
    ("results", "hypothesis"): "PP10",
    ("results", "robustness"): "PP10",
    ("results", "exploratory"): "PP09",
    ("discussion", "answer"): "PP12",
    ("discussion", "prior studies"): "PP11-N",
    ("discussion", "implications"): "PP12",
}
#: The pattern of a paragraph no slot fixes, by the first move it makes.
PATTERN_OF_MOVE = {
    "territory": "PP01",
    "niche": "PP02",
    "occupy": "PP03",
    "approach": "PP03",
    "contributions": "PP03",
    "overview": "PP09",
    "hypotheses": "PP10",
    "robustness": "PP10",
    "exploratory": "PP09",
    "answer": "PP12",
    "comparison": "PP11",
    "implications": "PP12",
    "so_what": "PP12",
    "strengths": "PP15",
    "open_questions": "PP15",
    "summary": "PP14",
    "next_step": "PP14",
}
#: The pattern of every paragraph of a section, whatever its moves.
PATTERN_OF_SECTION = {"limitations": "PP13", "conclusion": "PP14", "related_work": "PP11"}
#: Where each section stands in the paper's OCAR story (Schimel, 4.3, pp. 32-33): background
#: extends the opening; the challenge closes the Introduction; the action runs through Data,
#: Methods, Results and most of the Discussion; the resolution is the Discussion's last part and
#: the Conclusion.
OCAR_OF_SECTION: dict[str, Ocar] = {
    "related_work": "opening",
    "data": "action",
    "methods": "action",
    "results": "action",
    "discussion": "action",
    "limitations": "action",
    "conclusion": "resolution",
}
#: The Introduction's slots that open the story: its context and what prior studies report.
OPENING_SLOTS = ("context", "literature", "prior studies")
#: Sections whose paragraphs lead with a pattern and develop it (8.1, 8.2.3).
LEAD_DEVELOP = ("data", "methods", "results")
#: What a paragraph of each pattern does for the argument.
ROLE_OF_PATTERN: dict[str, ArgumentRole] = {
    "PP01": "context",
    "PP02": "problem",
    "PP02-N": "problem",
    "PP03": "point",
    "PP09": "evidence",
    "PP10": "evidence",
    "PP11": "background",
    "PP11-N": "background",
    "PP12-W": "warrant",
    "PP13": "limitation",
    "PP14": "point",
    "PP15": "acknowledgment",
}
#: The role a paragraph takes from what it carries, when its pattern does not fix one.
ROLE_OF_STATEMENT: dict[str, ArgumentRole] = {
    "conclusion": "point",
    "finding": "reason",
    "acknowledgment": "acknowledgment",
    "warrant": "warrant",
    "limitation": "limitation",
    "implication": "significance",
    "hypothesis": "further_research",
    "background": "background",
    "comparison": "background",
    "gap": "problem",
    "question": "problem",
    "objective": "point",
    "note": "evidence",
}


def argument_role(
    section_id: str, pattern: str, carried: list[str], keys: list[str], holds: bool
) -> ArgumentRole | None:
    """What a paragraph does for the argument: by its pattern, then by the first statement it
    carries (``carried``: their types, in order), then by the values it reports. A paragraph that
    carries nothing, reports nothing, cites no prior study and holds no placeholder (``holds``)
    does nothing for it (13.4, item 4)."""
    if section_id in ("data", "methods"):
        return "method"
    if pattern in ROLE_OF_PATTERN and (carried or keys or holds):
        return ROLE_OF_PATTERN[pattern]
    role = next((ROLE_OF_STATEMENT[t] for t in carried if t in ROLE_OF_STATEMENT), None)
    if role is not None:
        return role
    return "evidence" if keys else None


def paragraph_role(
    section_id: str,
    contract: ParagraphContract,
    slot: str | None,
    declared: str | None,
    types: dict[str, str],
) -> ArgumentRole | None:
    """What a planned paragraph does for the argument, as the tree records it: from its pattern
    (``declared``: the one its skeleton slot names), the types of the statements it carries
    (``types``), the values it reports, and a placeholder or a citation it holds."""
    pattern = pattern_of(section_id, slot, contract.moves, declared)
    roles = [s.role for s in contract.sentences]
    return argument_role(
        section_id,
        pattern,
        [types.get(x, "") for x in contract.statements],
        contract.keys,
        # A placeholder, or a citation of a prior study, is what it carries.
        "placeholder" in roles or bool(contract.cites),
    )


def idle_problems(
    section_id: str,
    contracts: list[ParagraphContract],
    slots: dict[str, str | None],
    skeleton: Skeleton | None,
    types: dict[str, str],
) -> list[str]:
    """The planned paragraphs that do nothing for the argument (The Craft of Research, 13.4,
    item 4), told to the planner so it fixes them before the checkpoint scores them."""
    declared = {x.name: x.pattern for x in skeleton.slots} if skeleton else {}
    return [
        f"paragraph {c.paragraph_id} does nothing for the argument (The Craft of Research, 13.4, "
        "item 4): none of its sentences carries a statement it argues, a value or a source; "
        "give its point sentence the statement the paragraph argues, or cut the paragraph"
        for c in contracts
        if paragraph_role(
            section_id, c, slots.get(c.paragraph_id), declared.get(slots.get(c.paragraph_id)), types
        )
        is None
    ]


#: Patterns whose paragraph builds to its point wherever it stands.
BUILDS_TO_POINT = ("PP12-W",)
#: A paragraph longer than this many sentences may build to its point (11.2): the stage's
#: default, which the settings may change; the book gives no number.
LONG_PARAGRAPH = 6


def pattern_of(
    section_id: str, slot: str | None, moves: list[str], declared: str | None = None
) -> str:
    """``declared``: the pattern the skeleton slot itself names, as a warrant-first one does."""
    if declared:
        return declared
    if section_id in PATTERN_OF_SECTION:
        return PATTERN_OF_SECTION[section_id]
    if slot is not None:
        base = slot.split(" ")[0] if slot.startswith("hypothesis ") else slot
        if (section_id, base) in PATTERN_OF_SLOT:
            return PATTERN_OF_SLOT[(section_id, base)]
    return next((PATTERN_OF_MOVE[m] for m in moves if m in PATTERN_OF_MOVE), "PP12")


def shape_of(
    section_id: str,
    index: int,
    count: int,
    turning: bool,
    roles: list[str],
    pattern: str = "",
    long_paragraph: int = LONG_PARAGRAPH,
    *,
    closes_on_point: bool = True,
    opens_on_argument: bool = True,
) -> Shape:
    """Point-first unless the paragraph may build to its point and is planned to: its closing
    sentence makes the point, or it is long enough to need building to (11.1-11.2). It builds to
    its point only when that closing sentence carries it (``closes_on_point``). A paragraph that
    builds to its point from an argument is LDR, strong at both ends; one whose opening only sets
    the stage (the issue, the question) is OCAR (11.2). A warrant-first paragraph builds to the
    claim its warrant licenses (The Craft of Research, 12.1.4)."""
    closing = [r for r in roles if r not in TRAILING]
    builds = pattern in BUILDS_TO_POINT
    if (
        closes_on_point
        and (builds or point_last_allowed(section_id, index, count, turning))
        and (
            (closing and closing[-1] in ("point", "summary", "significance"))
            or len(roles) > long_paragraph
        )
    ):
        return "LDR" if opens_on_argument else "OCAR"
    return "LD" if section_id in LEAD_DEVELOP else "TS-D"


def point_of(contract: ParagraphContract, shape: Shape) -> str | None:
    """The statement a paragraph makes its point: the first it states, or, when it builds to
    its point, the last it states before the research it leaves open and the limits it sets. A
    sentence with the role point carries the paper's main point, which is not always its
    paragraph's."""
    carrying = [x for x in contract.sentences if x.statements]
    if shape in POINT_LAST:
        ends = [x for x in carrying if x.role not in TRAILING]
        point = ends[-1] if ends else None
    else:
        point = carrying[0] if carrying else None
    return point.statements[0] if point else None


def build_tree(
    erp_snapshot: str,
    argument_plan_version: int,
    story_version: int,
    sections: list[dict[str, Any]],
    planned: dict[str, list[dict[str, Any]]],
    skeletons: dict[str, Skeleton],
    code_sections: tuple[str, ...],
    texts: dict[str, str] | None = None,
    key_terms: list[str] = (),
    define: list[str] = (),
    types: dict[str, str] | None = None,
    long_paragraph: int = LONG_PARAGRAPH,
    statement_spans: dict[str, list[str]] | None = None,
    core: Callable[[Any], str | None] | None = None,
) -> ManuscriptTree:
    """The tree from the outline's sections and the paragraphs planned for each. ``planned``: by
    section, each paragraph's contract with the skeleton slot it fills, its risk and its status.
    ``code_sections``: the sections code writes from the record, which have no paragraph plan.
    ``texts``: each statement's words, which say which terms a sentence will use; ``key_terms``:
    the story's key terms; ``define``: the terms defined where they are first used; ``types``:
    each statement's type, which says what a paragraph does for the argument; ``core``: the text
    code writes in place of a planned sentence, if any."""
    n_par = n_sen = 0
    nodes = []
    for i, sec in enumerate(sections, start=1):
        sid = sec["section_id"]
        written_by = "code" if sid in code_sections else "model"
        paragraphs = []
        mine = planned.get(sid, [])
        sk = skeletons.get(sid)
        declared = {x.name: x.pattern for x in sk.slots} if sk else {}
        for k, p in enumerate(mine):
            contract = ParagraphContract.model_validate(p)
            roles = [s.role for s in contract.sentences]
            after = (mine[k - 1].get("slot") or "") if k else ""
            turns = p.get("slot") is None and after.startswith("hypothesis ")
            pattern = pattern_of(sid, p.get("slot"), contract.moves, declared.get(p.get("slot")))
            opening = contract.sentences[0] if contract.sentences else None
            shape = shape_of(
                sid,
                k,
                len(mine),
                turns,
                roles,
                pattern,
                long_paragraph,
                closes_on_point=bool(roles and contract.sentences[closing_index(roles)].statements),
                opens_on_argument=opening is not None
                and argues(opening.role, opening.statements, types),
            )
            sentences = []
            for plan in contract.sentences:
                n_sen += 1
                sentences.append(
                    SentenceNode(
                        uid=f"sen-{n_sen}",
                        function=plan.role,
                        statements=plan.statements,
                        keys=plan.keys,
                        cites=plan.cites,
                        spans=list(
                            dict.fromkeys(
                                [
                                    *plan.spans,
                                    *(
                                        x
                                        for sid in plan.statements
                                        for x in (statement_spans or {}).get(sid, [])
                                    ),
                                ]
                            )
                        ),
                        origin="author"
                        if plan.role == "placeholder"
                        else "code"
                        if core and core(plan)
                        else "model",
                    )
                )
            n_par += 1
            ocar = OCAR_OF_SECTION.get(sid)
            if sid == "introduction":
                ocar = "opening" if p.get("slot") in OPENING_SLOTS else "challenge"
            elif sid == "discussion" and k == len(mine) - 1:
                ocar = "resolution"
            paragraphs.append(
                ParagraphNode(
                    uid=f"par-{n_par}",
                    paragraph_id=contract.paragraph_id,
                    slot=p.get("slot"),
                    pattern=pattern,
                    argument_role=paragraph_role(
                        sid, contract, p.get("slot"), declared.get(p.get("slot")), types or {}
                    ),
                    shape=shape,
                    ocar=ocar,
                    point=point_of(contract, shape),
                    data=list(
                        dict.fromkeys([*contract.statements, *contract.keys, *contract.cites])
                    ),
                    job=contract.job,
                    adds=contract.adds,
                    moves=contract.moves,
                    obligations=contract.obligations,
                    needs=contract.needs,
                    risk=p.get("risk", 0),
                    state="author" if "placeholder" in roles else "planned",
                    single_sentence=contract.single_sentence,
                    sentences=sentences,
                )
            )
        nodes.append(
            SectionNode(
                uid=f"sec-{i}",
                template=sid,
                written_by=written_by,
                anchors=list(dict.fromkeys([*sec.get("statements", []), *sec.get("exhibits", [])])),
                slots=sk.as_json()["slots"] if sk else [],
                paragraphs=paragraphs,
            )
        )
    tree = ManuscriptTree(
        erp_snapshot=erp_snapshot,
        argument_plan_version=argument_plan_version,
        story_version=story_version,
        sections=nodes,
        policies=[{**asdict(p), "scope": "paper"} for p in craft.POLICIES],
    )
    if texts is not None:
        place_terms(tree, texts, [t for t in key_terms if t], [t for t in define if t])
    return tree


def _says(node_statements: list[str], texts: dict[str, str]) -> str:
    return " ".join(texts.get(x, "") for x in node_statements)


#: The skeleton slots of a hypothesis's paragraphs, by section; the slot names the hypothesis or
#: claim the group argues ("hypothesis H2", "reason H1").
GROUP_SLOTS = {"results": "hypothesis ", "discussion": "reason "}
#: Words of a hypothesis that say how it is tested, not what it is about.
_FRAMING = frozenset(
    [
        "hypothesised",
        "hypothesized",
        "hypothesis",
        "expected",
        "predicted",
        "estimated",
        "than",
        "larger",
        "smaller",
        "higher",
        "lower",
        "greater",
        "below",
        "above",
        "more",
        "less",
        "least",
        "most",
        "exceed",
        "exceeds",
        "using",
        "same",
    ]
)
#: Words that open a clause ("students whose admission grade …"): a term never runs into one.
_CLAUSE = frozenset(["who", "whose", "whom", "where", "when", "whether", "if"])
#: A model, a treatment or a measure named by an abbreviation ("GB-ES1", "LR-E").
_ABBREVIATION = re.compile(r"[A-Z][A-Z0-9]*(?:-[A-Z0-9]+)+|[A-Z]{2,}[0-9]*")


def group_terms(own: str, others: list[str], exclude: list[str]) -> list[str]:
    """The words that set one hypothesis apart from the others of its section, best first
    (The Craft of Research, 13.4, item 6: each section has key terms of its own, beyond those of
    the main point): runs of three or more words, then an abbreviation, then runs of two, each run
    cut to its last three words, where its head noun stands ("median admission grade"). A word the
    other hypotheses or the ``exclude`` terms use, one that only frames the test, one that only
    relates two words ("among") or one that opens a clause, ends a run."""
    taken = craft.style_stems(" ".join([*others, *exclude]))
    named = {w for text in [*others, *exclude] for w in _ABBREVIATION.findall(text)}
    runs: list[list[str]] = []
    run: list[str] = []
    for word in re.findall(r"[A-Za-z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)*", own):
        if _ABBREVIATION.fullmatch(word):
            runs.append(run)
            run = []
            if word not in named:
                runs.append([word])
            continue
        mine = craft.style_stems(word)
        lower = word.lower()
        if (
            mine
            and not mine & taken
            and lower not in _FRAMING | _CLAUSE | RELATING | FUNCTION_WORDS
        ):
            run.append(word)
        else:
            runs.append(run)
            run = []
    runs.append(run)
    long = [" ".join(r[-3:]) for r in runs if len(r) >= 3]
    short = [r[0] for r in runs if len(r) == 1 and _ABBREVIATION.fullmatch(r[0])]
    pairs = [" ".join(r) for r in runs if len(r) == 2]
    return list(dict.fromkeys([*long, *short, *pairs]))


def says_term(text: str, term: str) -> bool:
    """The text uses the term: an abbreviation as written, any other term as ``has_term``
    finds it."""
    if _ABBREVIATION.fullmatch(term):
        return re.search(rf"(?<![\w-]){re.escape(term)}(?![\w-])", text) is not None
    return craft.has_term(text, term)


#: Where a sentence's clauses part: each says a thing of its own.
CLAUSE_PARTS = re.compile(r"[;,:]|\b(?:while|whereas|although|but)\b", re.I)
#: A clause that denies what it says ("the results do not establish a larger gain").
DENIED = re.compile(r"\b(?:not|no|cannot|never|neither|nor|without)\b", re.I)


def asserted_at(said: str, term: str) -> tuple[int, int]:
    """Where ``said`` first asserts ``term``: the first clause that says it and does not deny it,
    then how far into that clause its first word stands (the subject before the object). A term
    said only in denied clauses, or not at all, comes after every one said."""
    clauses = CLAUSE_PARTS.split(said)
    first = term.split()[0].lower()[:5]
    for n, c in enumerate(clauses):
        if c and not DENIED.search(c) and craft.has_term(c, term):
            at = c.lower().find(first)
            return n, at if at >= 0 else len(c)
    return len(clauses), 0


def fitting_term(said: str, key_terms: list[str], common: str | None) -> str | None:
    """The key term that belongs to what a paragraph says: one whose every content word its
    statements say (a term is its words together: "flagged" alone is not "Recall at 20%
    flagged"), the longest such, the section's most used one on a tie; none when no key term
    is said whole."""
    words = own_words(said)
    best, shared = None, 0
    for t in sorted(key_terms, key=lambda t: t != common):
        own = own_words(t)
        if own and own <= words and len(own) > shared:
            best, shared = t, len(own)
    return best


def place_terms(
    tree: ManuscriptTree, texts: dict[str, str], key_terms: list[str], define: list[str]
) -> None:
    """Where each term goes, decided when the paper is planned. A term to define is defined in
    the first sentence that uses it, at the sentence's end, and is known after (15.1.1). Each
    section's opening and resolution width are the key terms they name (5.6). Each paragraph
    uses a key term (The Craft of Research, 13.4, item 1): one its statements say, else the one
    its section uses most, which its point sentence is planned to remind the reader of. A
    paragraph opens on a term the paragraph before ended its argument on (Schimel, 13.1): a key
    term or a term to define that the last sentence carrying a statement says."""
    defined: set[str] = set()
    for section in tree.sections:
        for p in section.paragraphs:
            for s in p.sentences:
                said = _says(s.statements, texts)
                for t in define:
                    if craft.has_term(said, t):
                        s.terms.append(
                            TermUse(term=t, placement="known" if t in defined else "define")
                        )
                        defined.add(t)
                for t in key_terms:
                    if t not in define and craft.has_term(said, t):
                        s.terms.append(TermUse(term=t, placement="known"))
        if section.template == "introduction" and section.paragraphs:
            first = section.paragraphs[0].sentences[0]
            section.width = [
                t for t in key_terms if craft.has_term(_says(first.statements, texts), t)
            ]
        if section.template == "conclusion" and section.paragraphs:
            said = " ".join(_says(s.statements, texts) for s in section.paragraphs[-1].sentences)
            section.width = [t for t in key_terms if craft.has_term(said, t)]
        for p in section.paragraphs:
            used = list(
                dict.fromkeys(u.term for s in p.sentences for u in s.terms if u.term in key_terms)
            )
            point = next((s for s in p.sentences if p.point in s.statements), None)
            about = _says(point.statements, texts) if point else ""
            # The paragraph's term is the one its point says first, in a clause that asserts it
            # ("… add information to enrolment data, while the results do not establish a larger
            # below-median gain" is about enrolment data), not the first in the list of terms.
            p.key_term = (
                min(used, key=lambda t: (asserted_at(about, t), key_terms.index(t)))
                if used
                else None
            )
        counts = Counter(p.key_term for p in section.paragraphs if p.key_term)
        common = counts.most_common(1)[0][0] if counts else (key_terms[0] if key_terms else None)
        for p in section.paragraphs:
            if p.key_term is None and p.state == "planned" and p.sentences:
                said = " ".join(_says(s.statements, texts) for s in p.sentences)
                fit = fitting_term(said, key_terms, common)
                if fit is None:
                    # No key term belongs to what the paragraph says: one put in anyway reads
                    # as forced, or says what the paragraph does not (13.4, item 1 asks for
                    # most paragraphs, not every one).
                    continue
                p.key_term = fit
                # Reminded inside the paragraph, never as the words it opens on: a paragraph
                # opens on its own subject (13.5), and a term every paragraph opened on would
                # make each open alike.
                later = p.sentences[1:] or p.sentences
                at = next((s for s in later if p.point in s.statements), later[-1])
                at.terms.append(TermUse(term=fit, placement="remind"))
        threads = [*key_terms, *(t for t in define if t not in key_terms)]
        # A term most of the section's paragraphs say carries the reader nowhere: opening on it
        # links nothing, and every paragraph would open alike. The link is a term the paragraph
        # before ended on that is its own.
        said = [
            " ".join(_says(s.statements, texts) for s in p.sentences) for p in section.paragraphs
        ]
        everywhere = {
            t
            for t in threads
            if len(said) > 2 and 2 * sum(craft.has_term(x, t) for x in said) >= len(said)
        }
        for before, p in zip(section.paragraphs, section.paragraphs[1:], strict=False):
            argued = [s for s in before.sentences if s.statements]
            ended = _says(argued[-1].statements, texts) if argued else ""
            # The link is a term the paragraph before ended on that this paragraph's own opening
            # is about: a paragraph opens on its own subject (13.5), so a term only the end of the
            # one before says (the claim a limitation closed on) is no link into a paragraph on
            # another threat. The thread moves on: a term the paragraph before opened on is not
            # opened on again, so two paragraphs in a row never open on the same words.
            opening = _says(p.sentences[0].statements, texts) if p.sentences else ""
            p.link_in = next(
                (
                    t
                    for t in threads
                    if t not in everywhere
                    and t != before.link_in
                    and craft.has_term(ended, t)
                    and craft.has_term(opening, t)
                ),
                None,
            )
        prefix = GROUP_SLOTS.get(section.template)
        grouped = [p for p in section.paragraphs if prefix and (p.slot or "").startswith(prefix)]
        ids = {p.paragraph_id: (p.slot or "").removeprefix(prefix or "").strip() for p in grouped}
        for p in grouped:
            own = texts.get(ids[p.paragraph_id], "")
            others = [texts.get(x, "") for x in set(ids.values()) - {ids[p.paragraph_id]}]
            found = group_terms(own, others, [*key_terms, *define]) if own else []
            p.group_term = found[0] if found else None


def skeleton_manifest(
    tree: ManuscriptTree,
    provenance: dict[str, Any],
    gates: dict[str, dict[str, Any]],
    ledger: list[dict[str, Any]],
) -> dict[str, Any]:
    """The planned paper as it leaves the run: what it is built from (the record's id, version
    and checksum, and the versions of the argument plan and the story), the record's provenance,
    every node with what it is bound to (each paragraph's slot, pattern and data, each
    sentence's statements, values and sources), and who decided each checkpoint, with the log
    of every approval, reopening and note."""
    return {
        "schema": "writing.manuscript_skeleton/v1",
        "source": {
            "erp": tree.erp_snapshot,
            "argument_plan_version": tree.argument_plan_version,
            "story_version": tree.story_version,
        },
        "provenance": provenance,
        "tree": tree.model_dump(mode="json"),
        "approvals": {
            key: {k: v for k, v in state.items() if k in ("status", "option", "by", "at")}
            for key, state in gates.items()
        },
        "ledger": ledger,
    }


def contracts_in(tree: ManuscriptTree) -> list[dict[str, Any]]:
    """Each planned paragraph as the contract the draft is written from, in the paper's order."""
    return [
        {
            "section_id": s.template,
            "paragraph_id": p.paragraph_id,
            "job": p.job,
            "adds": p.adds,
            "moves": p.moves,
            "sentences": [
                {"role": x.function, "statements": x.statements, "keys": x.keys, "cites": x.cites}
                for x in p.sentences
            ],
            "obligations": p.obligations,
            "needs": p.needs,
            "status": "ok",
            "risk": p.risk,
        }
        for s, p in tree.paragraphs()
    ]
