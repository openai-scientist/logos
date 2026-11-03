"""The paper's story as a whole, read on the written text (Schimel, *Writing Science*): it opens
and closes on the same problem (5.6, fig. 5.1); its resolution adds no new idea and does its
three jobs (9.2.2, 9.3); each paragraph is one arc (10.1) whose point stands where its shape
puts it (11.1-11.2) and picks up the paragraph before it (13.1); the Introduction states its
problem before its answer (6.2.2) and asks its question before it states its objective (7.2).

``structure_problems`` are what no paper may keep; ``structure_issues`` are what the revision's
reverse outline and flow passes look at.
"""

from __future__ import annotations

import re

from logos_writing import craft
from logos_writing.paper import Frame, Paper, WrittenSection
from logos_writing.style import plain, stems
from logos_writing.tokens import token_keys
from logos_writing.tree import POINT_LAST, TRAILING, ManuscriptTree

#: Words of at least this many letters count as content when looking for a new idea.
CONTENT_LETTERS = 6


def _sid(paragraph_id: str, n: int) -> str:
    return f"{paragraph_id}.s{n}"


def width(texts: list[str], key_terms: list[str]) -> list[str]:
    """The key terms a stretch of text names: how wide it opens or closes (5.6)."""
    return [t for t in key_terms if any(craft.has_term(x, t) for x in texts)]


def _ends(paper: Paper) -> tuple[str | None, list[str], str | None, list[str]]:
    """The Introduction's first sentence and the Conclusion's last paragraph, with ids."""
    intro, conclusion = paper.section("introduction"), paper.section("conclusion")
    opening = closing = None
    open_text: list[str] = []
    close_text: list[str] = []
    if intro and intro.paragraphs and intro.paragraphs[0].sentences:
        opening = _sid(intro.paragraphs[0].paragraph_id, 1)
        open_text = [intro.paragraphs[0].sentences[0].text]
    if conclusion and conclusion.paragraphs and conclusion.paragraphs[-1].sentences:
        last = conclusion.paragraphs[-1]
        closing = _sid(last.paragraph_id, 1)
        close_text = [s.text for s in last.sentences]
    return opening, open_text, closing, close_text


def _types(frame: Frame, statements: list[str]) -> set[str]:
    return {frame.statements[s].type for s in statements if s in frame.statements}


def _last_sentence(section: WrittenSection | None):
    if section is None or not section.paragraphs or not section.paragraphs[-1].sentences:
        return None, None
    p = section.paragraphs[-1]
    return _sid(p.paragraph_id, len(p.sentences)), p.sentences[-1]


def structure_problems(paper: Paper, frame: Frame, tree: ManuscriptTree | None = None) -> list[str]:
    """What the story of a written paper may not keep: an end that shares no key term with its
    opening, a Discussion that ends on a limit or a call for more work, an objective before the
    question, and a paragraph whose point has moved to its middle."""
    out = []
    opening, open_text, closing, close_text = _ends(paper)
    terms = [t for t in frame.key_terms if t]
    if (
        terms
        and open_text
        and close_text
        and not set(width(open_text, terms)) & set(width(close_text, terms))
    ):
        out.append(
            f"{closing}: the Conclusion's last paragraph shares no key term with the "
            "Introduction's first sentence; close on the problem the paper opened with"
        )
    sid, last = _last_sentence(paper.section("discussion"))
    if last is not None and (
        craft.WEAK_END.search(last.text)
        or "limitation" in _types(frame, last.statements)
        or plain(last.text).rstrip().endswith("?")
    ):
        out.append(
            f"{sid}: the Discussion ends on what was learned, never on a limit, a question left "
            "open or a call for more work"
        )
    intro = paper.section("introduction")
    if intro is not None:
        kinds = [
            (_sid(p.paragraph_id, n), _types(frame, s.statements))
            for p in intro.paragraphs
            for n, s in enumerate(p.sentences, start=1)
        ]
        asked = next((i for i, (_, k) in enumerate(kinds) if "question" in k), None)
        aimed = next((i for i, (_, k) in enumerate(kinds) if "objective" in k), None)
        if asked is not None and aimed is not None and aimed < asked:
            out.append(
                f"{kinds[aimed][0]}: the Introduction states its objective before it asks its "
                "question; ask first"
            )
    if tree is not None:
        out += point_problems(paper, tree)
    return out


def point_problems(paper: Paper, tree: ManuscriptTree) -> list[str]:
    """Each paragraph's point where its planned shape puts it: in its first sentence, or, when it
    builds to its point, in the last sentence before the research it leaves open (11.1-11.2)."""
    out = []
    for _, node in tree.paragraphs():
        para = paper.paragraph(node.paragraph_id)
        if para is None or node.point is None or node.state == "author":
            continue
        at = [n for n, s in enumerate(para.sentences) if node.point in s.statements]
        if not at:
            continue  # the point was cut or moved to another paragraph: the arcs say so
        if node.shape in POINT_LAST:
            ends = [n for n, s in enumerate(para.sentences) if s.role not in TRAILING]
            want = ends[-1] if ends else len(para.sentences) - 1
            where = "last"
        else:
            want, where = 0, "first"
        if want not in at:
            out.append(
                f"{_sid(node.paragraph_id, at[0] + 1)}: the paragraph's point ({node.point}) "
                f"belongs in its {where} sentence"
            )
    return out


def structure_issues(
    paper: Paper, frame: Frame, tree: ManuscriptTree | None = None
) -> list[craft.Issue]:
    """What the reverse outline and the flow passes look at: how wide the paper opens and closes,
    a new idea in the resolution and its three jobs, broken arcs, the answer before the problem
    in the Introduction, an opening sentence that leads nowhere, and paragraphs that do not pick
    up the one before."""
    out: list[craft.Issue] = []
    terms = [t for t in frame.key_terms if t]
    opening, open_text, closing, close_text = _ends(paper)
    if terms and open_text and close_text:
        opened, closed = width(open_text, terms), width(close_text, terms)
        promised = [t for t in opened if t not in closed]
        if promised:
            out.append(
                craft.Issue(
                    closing,
                    craft.REVERSE_OUTLINE,
                    f"the end does not come back to {', '.join(promised)}, which the opening "
                    "names: the paper promises more than it delivers",
                )
            )
        sold = [t for t in closed if t not in opened]
        if sold:
            out.append(
                craft.Issue(
                    opening,
                    craft.REVERSE_OUTLINE,
                    f"the opening does not name {', '.join(sold)}, which the end resolves: the "
                    "paper sells its result short",
                )
            )
    out += resolution_issues(paper, frame, closing, close_text, open_text)
    if opening and open_text and terms:
        stress = " ".join(plain(open_text[0]).split()[len(plain(open_text[0]).split()) // 2 :])
        if not width([stress], terms):
            out.append(
                craft.Issue(
                    opening,
                    craft.REVERSE_OUTLINE,
                    "the first sentence ends on none of the paper's key terms: end it on the term "
                    "the next sentence takes up (5.7)",
                )
            )
    out += introduction_order_issues(paper, frame)
    if frame.cards:
        out += attribution_issues(paper)
    if tree is not None:
        out += arc_issues(paper, tree)
        out += link_issues(paper, tree)
    return out


def resolution_issues(
    paper: Paper,
    frame: Frame,
    closing: str | None,
    close_text: list[str],
    open_text: list[str],
) -> list[craft.Issue]:
    """The Conclusion's last paragraph brings in no idea the paper has not raised (9.2.2) and
    does three jobs: it
    sums up the main result, answers the question and says what that means for the problem the
    paper opened with (9.3)."""
    conclusion = paper.section("conclusion")
    if closing is None or conclusion is None:
        return []
    out = []
    last = conclusion.paragraphs[-1]
    # Said anywhere before the end: a limit the Limitations raised may be the research the end
    # names; what is new is what the resolution raises first (9.2.2).
    said_before = {
        x
        for section in paper.sections
        if section.section_id != "conclusion"
        for p in section.paragraphs
        for s in p.sentences
        for x in s.statements
    }
    told = [x for s in last.sentences for x in s.statements]
    fresh = [x for x in dict.fromkeys(told) if x not in said_before]
    earlier = " ".join(
        s.text
        for section in paper.sections
        for p in section.paragraphs
        if p is not last
        for s in p.sentences
    )
    known = stems(earlier) | stems(" ".join(frame.key_terms)) | stems(" ".join(frame.terms))
    words = {w for t in close_text for w in craft._bare(plain(t)).lower().split() if w.isalpha()}
    unseen = sorted(w for w in words if len(w) >= CONTENT_LETTERS and not stems(w) & known)
    if fresh or unseen:
        what = [*fresh, *unseen[:3]]
        out.append(
            craft.Issue(
                closing,
                craft.REVERSE_OUTLINE,
                f"the last paragraph raises what the paper has not said before ({', '.join(what)}):"
                " the end resolves what the paper opened; it starts nothing new",
            )
        )
    message = frame.story.message if frame.story else None
    keys = set(frame.statements[message].keys) if message in frame.statements else set()
    marks = {k.split(".")[0] for t in close_text for k, _ in token_keys(t)}
    question = {s for s, st in frame.statements.items() if st.type == "question"}
    jobs = []
    if keys and not keys & marks:
        jobs.append("sum up the main result with its value")
    if not (set(told) & (question | ({message} if message else set()))):
        jobs.append("answer the question")
    terms = [t for t in frame.key_terms if t]
    if terms and open_text and not set(width(open_text, terms)) & set(width(close_text, terms)):
        jobs.append("say what the answer means for the problem the paper opened with")
    if jobs:
        out.append(
            craft.Issue(
                closing,
                craft.REVERSE_OUTLINE,
                "the last paragraph does not " + "; nor ".join(jobs),
            )
        )
    return out


def introduction_order_issues(paper: Paper, frame: Frame) -> list[craft.Issue]:
    """The Introduction states the problem before the answer (6.2.2): no method sentence comes
    before the sentence that states what is not known or asks the question."""
    intro = paper.section("introduction")
    if intro is None:
        return []
    order = [
        (_sid(p.paragraph_id, n), s)
        for p in intro.paragraphs
        for n, s in enumerate(p.sentences, start=1)
    ]
    problem = next(
        (i for i, (_, s) in enumerate(order) if _types(frame, s.statements) & {"question", "gap"}),
        None,
    )
    method = next((i for i, (_, s) in enumerate(order) if s.role == "method"), None)
    if problem is not None and method is not None and method < problem:
        return [
            craft.Issue(
                order[method][0],
                craft.REVERSE_OUTLINE,
                "the Introduction says how the study answers before it says what is asked: "
                "state the question first, then the approach (“To learn X, we did Y”)",
            )
        ]
    return []


def arc_issues(paper: Paper, tree: ManuscriptTree) -> list[craft.Issue]:
    """A paragraph is one arc (10.1): a sentence that carries a statement planned for another
    paragraph breaks it, and a point taken up again in a paragraph that does not follow the one
    that first made it splits its story (fig. 10.3)."""
    out = []
    home: dict[str, str] = {}
    for _, node in tree.paragraphs():
        for x in node.data:
            home.setdefault(x, node.paragraph_id)
    for section in paper.sections:
        points: dict[str, int] = {}
        for i, p in enumerate(section.paragraphs):
            node = next((n for _, n in tree.paragraphs() if n.paragraph_id == p.paragraph_id), None)
            if node is None:
                continue
            for n, s in enumerate(p.sentences, start=1):
                strays = [
                    x
                    for x in s.statements
                    if x not in node.data and home.get(x) not in (None, p.paragraph_id)
                ]
                if strays:
                    out.append(
                        craft.Issue(
                            _sid(p.paragraph_id, n),
                            craft.REVERSE_OUTLINE,
                            f"carries {', '.join(strays)}, which the plan gives paragraph "
                            f"{home[strays[0]]}: say it there, so each paragraph stays one arc",
                        )
                    )
            if node.point:
                if node.point in points and points[node.point] < i - 1:
                    out.append(
                        craft.Issue(
                            _sid(p.paragraph_id, 1),
                            craft.REVERSE_OUTLINE,
                            f"takes up {node.point} again after the paper moved on: keep a "
                            "topic in paragraphs that follow each other",
                        )
                    )
                points.setdefault(node.point, i)
    return out


def link_issues(paper: Paper, tree: ManuscriptTree) -> list[craft.Issue]:
    """One paragraph leads into the next (13.1): where the plan links two paragraphs by a term,
    the second opens on it."""
    out = []
    for _, node in tree.paragraphs():
        if not node.link_in:
            continue
        p = paper.paragraph(node.paragraph_id)
        if p is None or not p.sentences:
            continue
        opening = " ".join(plain(p.sentences[0].text).split()[:7])
        if not craft.has_term(opening, node.link_in):
            out.append(
                craft.Issue(
                    _sid(node.paragraph_id, 1),
                    craft.FLOW,
                    f"open on “{node.link_in}”, which the paragraph before ended on, so the "
                    "reader is carried across",
                )
            )
    return out


def _first_use(paper: Paper, frame: Frame, term: str):
    """The body sentence that first uses a term, with its id; None when code wrote it (code
    defines what it writes) or no sentence uses it."""
    for section in paper.sections:
        for p in section.paragraphs:
            for n, s in enumerate(p.sentences, start=1):
                if craft.has_term(s.text, term):
                    return (None, None) if frame.trusted(s) else (_sid(p.paragraph_id, n), s)
    return None, None


def definition_problems(paper: Paper, frame: Frame, define: list[str]) -> list[str]:
    """A term readers must be told is never first met in a sentence's opening, where readers
    take what they read as known (Schimel, 12.1-12.3, 15.1.1)."""
    out = []
    for term in define:
        sid, s = _first_use(paper, frame, term)
        if s is not None and craft.has_term(" ".join(plain(s.text).split()[:7]), term):
            out.append(
                f"{sid}: “{term}” is first used in the sentence's opening, as if readers knew it; "
                "define it at the end of the sentence where it first appears"
            )
    return out


def definition_issues(paper: Paper, frame: Frame, define: list[str]) -> list[craft.Issue]:
    """The sentence that first uses a term to define puts it where the stress falls: its last
    third (15.1.1)."""
    out = []
    for term in define:
        sid, s = _first_use(paper, frame, term)
        if s is None:
            continue
        words = plain(s.text).split()
        if not craft.has_term(" ".join(words[len(words) * 2 // 3 :]), term):
            out.append(
                craft.Issue(
                    sid,
                    craft.SENTENCE,
                    f"“{term}” is first used here: end the sentence on it and say what it means "
                    "(the record defines it)",
                )
            )
    return out


#: A sentence whose subject is a study's authors: "Smith et al. (2003) found …", "[@smith03]
#: reported …".
AUTHOR_SUBJECT = re.compile(
    r"^(\[@[\w:-]+\]|[A-Z][a-z]+( et al\.?| and [A-Z][a-z]+)? \(\d{4}\))\s+"
    r"(found|reported|showed|observed|noted|argued|suggested|demonstrated)\b"
)
#: Two sources set against each other, the one place the Introduction names authors.
DEBATE = re.compile(r"\b(although|whereas|while|but|in contrast)\b", re.I)


def attribution_issues(paper: Paper) -> list[craft.Issue]:
    """The Introduction is not a review of who found what (6.3): it says what is known, with the
    source after it ("X occurs [@smith03]"), and names authors only when two sources disagree."""
    intro = paper.section("introduction")
    if intro is None:
        return []
    out = []
    for p in intro.paragraphs:
        for n, s in enumerate(p.sentences, start=1):
            text = plain(s.text)
            if AUTHOR_SUBJECT.match(text) and not (
                DEBATE.search(text) and len(re.findall(r"\[@|\(\d{4}\)", text)) >= 2
            ):
                out.append(
                    craft.Issue(
                        _sid(p.paragraph_id, n),
                        craft.REVERSE_OUTLINE,
                        "the authors are the subject: say what is known and cite after it "
                        "(“X occurs [@key]”)",
                    )
                )
    return out
