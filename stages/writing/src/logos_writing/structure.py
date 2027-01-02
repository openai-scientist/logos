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
from logos_writing.paper import Frame, Paper, WrittenSection, main_point_homes
from logos_writing.style import plain, stems
from logos_writing.tokens import token_keys
from logos_writing.tree import POINT_LAST, TRAILING, ManuscriptTree

#: A citation in a written sentence.
CITED = re.compile(r"\[@")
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


#: A sentence that leaves a question open ("whether it holds remains open; a split by year would
#: answer it"): the research a Conclusion names before its last word, never that word itself.
OPEN_END = re.compile(
    r"\bremains? (?:open|unclear|unknown|untested|unanswered)\b|\bwould answer\b|"
    r"\b(?:is|are) (?:not yet|still not|still un)\w*\b",
    re.I,
)


def left_open(text: str) -> str:
    """The words of a text that leave a question open or call for more work, or nothing."""
    found = craft.WEAK_END.search(text) or OPEN_END.search(text)
    return found[0] if found else ""


#: Why an implication may not leave a question open: where it is said, and what to say instead.
IMPLICATION_LAST = (
    "leaves a question open, and the implication is the last thing the Discussion says, which "
    "ends on what was learned: say what the result lets the reader do within its scope (“…, "
    "within the evaluated months”); what is still untested is a limitation, said before it"
)


def _open_end(sentence, frame: Frame) -> bool:
    """The sentence ends on a limit, a question left open or a call for more work. An implication
    or a conclusion that carries its own bound ("…, while treating its input as forecast-dependent")
    still says what was learned: the limit there qualifies it, it is not where the paper ends."""
    types = _types(frame, sentence.statements)
    return bool(
        craft.WEAK_END.search(sentence.text)
        or OPEN_END.search(sentence.text)
        or sentence.role in ("further_research", "qualification")
        or ("limitation" in types and not types & {"implication", "conclusion"})
        or plain(sentence.text).rstrip().endswith("?")
    )


def discussion_end_problems(paper: Paper, frame: Frame) -> list[str]:
    """The Discussion and the Conclusion end on what was learned (Schimel, 9.2.3, 18.3.2: "but,
    yes"): the last sentence of each is no limit, no question left open and no call for more
    work, which belong before it or in the Limitations."""
    out = []
    for section_id, name in (("discussion", "Discussion"), ("conclusion", "Conclusion")):
        sid, last = _last_sentence(paper.section(section_id))
        if last is not None and _open_end(last, frame):
            out.append(
                f"{sid}: the {name} ends on what was learned, never on a limit, a question left "
                "open or a call for more work"
            )
    return out
    return []


def structure_problems(paper: Paper, frame: Frame, tree: ManuscriptTree | None = None) -> list[str]:
    """What the story of a written paper may not keep: an end that shares no key term with its
    opening, a Discussion that ends on a limit or a call for more work, an objective before the
    question, and a paragraph whose point has moved to its middle."""
    out = []
    opening, open_text, closing, close_text = _ends(paper)
    terms = [t for t in frame.key_terms if t]
    # held only to the key terms the opening names: an opening that names none leaves the end
    # nothing to share, and no Conclusion could pass (C01 v4)
    opened = set(width(open_text, terms)) if terms and open_text else set()
    if opened and close_text and not opened & set(width(close_text, terms)):
        out.append(
            f"{closing}: the Conclusion's last paragraph shares no key term with the "
            "Introduction's first sentence; close on the problem the paper opened with"
        )
    out += discussion_end_problems(paper, frame)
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
        out += point_problems(paper, tree) + undeveloped_problems(paper, tree)
    out += paper_wide_problems(paper, frame)
    return out


#: Words in a row two sentences of one section may share before one says what the other said:
#: past runs repeated a source's finding, a decision or the main point in runs of 8-14 words;
#: two sentences that report two values in one frame share at most 7 ("Below the median
#: admission grade, the gain was …" beside "Above …"), each value a word of its own.
SAME_RUN = 8
_WORD = re.compile(r"\{\{([^}|]+)[^}]*\}\}|\[@([^\]]+)\]|([a-z0-9%]+(?:[-'][a-z0-9]+)*)")


def _words(text: str) -> list[str]:
    """A sentence's words in order, each mark and citation one word by its key."""
    return [m.group(1) or m.group(2) or m.group(3) for m in _WORD.finditer(text.lower())]


def paper_wide_problems(paper: Paper, frame: Frame) -> list[str]:
    """What only the whole paper shows (v128 kept each in a paper every section of which had
    passed): a sentence that stands twice word for word, in two sections; the main point said
    beyond the four places the story gives it (the end of the Introduction, the opening of the
    Discussion, the end of the Conclusion, the closing of the Limitations), or twice in one; a
    limit carried by two paragraphs; two sentences of one section that share a run of words, one
    saying again what the other said (a source's finding, a decision, the question)."""
    out = []
    sentences = [
        (sec.section_id, i, p, _sid(p.paragraph_id, n), s)
        for sec in paper.sections
        for i, p in enumerate(sec.paragraphs)
        for n, s in enumerate(p.sentences, start=1)
    ]
    first: dict[str, str] = {}
    for _, _, _, sid, s in sentences:
        key = " ".join(s.text.split()).lower()
        if key in first:
            out.append(f"{sid}: says word for word what {first[key]} says; say it once")
        else:
            first.setdefault(key, sid)
    message = frame.story.message if frame.story else None
    if message:
        said: set[str] = set()
        for section_id, i, _, sid, s in sentences:
            if message not in s.statements:
                continue
            sec = paper.section(section_id)
            n = len(sec.paragraphs) if sec else 0
            # Once a section, and only in the paragraph the story gives it there.
            if main_point_homes(section_id, i == 0, i == n - 1) and section_id not in said:
                said.add(section_id)
            else:
                out.append(
                    f"{sid}: says the main point {message} again; the paper says it once at the "
                    "end of the Introduction, the opening of the Discussion, the end of the "
                    "Conclusion and the closing of the Limitations, nowhere else"
                )
    limits = {k for k, v in frame.statements.items() if v.type == "limitation"}
    # A limit's home is the paragraph of its threat in the Limitations, which the plan gives it;
    # a section before it that states the limit too is the one that says it again (C01 v2, v4:
    # the Discussion, read first, became the home, and the Limitations failed six hard rules no
    # rewriting of it could clear).
    homes: dict[str, str] = {}
    for section_id, _, p, _, s in sentences:
        if section_id == "limitations":
            for x in s.statements:
                if x in limits:
                    homes.setdefault(x, p.paragraph_id)  # its first paragraph there
    for section_id, _, p, sid, s in sentences:
        if section_id == "limitations":
            continue
        for x in s.statements:
            if x in limits and x in homes and homes[x] != p.paragraph_id:
                out.append(
                    f"{sid}: states the limit {x}, which {homes[x]} states: a limit is said "
                    "once, in the paragraph of its threat"
                )
    for section_id, _, p, sid, s in sentences:
        for x in s.statements:
            if x not in limits or (section_id != "limitations" and x in homes):
                continue  # a section before the Limitations was held to its home above
            home = homes.setdefault(x, p.paragraph_id)
            if home != p.paragraph_id:
                out.append(
                    f"{sid}: states the limit {x}, which {home} states: a limit is said once, in "
                    "the paragraph of its threat"
                )
    # The study's own names (a treatment, a metric and its definition, a unit, a key term) are
    # said as often as the thing is named: a run inside one is a name, not a thing said twice.
    spec = frame.evidence.pkg.protocol.specification
    names = [
        *(t.name for t in spec.treatments),
        *(x for m in spec.metrics for x in (m.name, m.definition)),
        *(u.name for u in spec.units),
        *frame.key_terms,
    ]
    named = {
        tuple(w[i : i + SAME_RUN])
        for name in names
        if name
        for w in [_words(name)]
        for i in range(len(w) - SAME_RUN + 1)
    }
    for sec in paper.sections:
        own = [
            (_sid(p.paragraph_id, n), s, _words(s.text))
            for p in sec.paragraphs
            for n, s in enumerate(p.sentences, start=1)
        ]
        for a, (sid_a, sa, wa) in enumerate(own):
            runs = {tuple(wa[i : i + SAME_RUN]) for i in range(len(wa) - SAME_RUN + 1)}
            for sid_b, sb, wb in own[a + 1 :]:
                if sa.origin == "code" and sb.origin == "code":
                    continue
                shared = next(
                    (
                        r
                        for i in range(len(wb) - SAME_RUN + 1)
                        if (r := tuple(wb[i : i + SAME_RUN])) in runs and r not in named
                    ),
                    None,
                )
                if shared:
                    out.append(
                        f"{sid_b}: says again what {sid_a} said (“{' '.join(shared)} …”): keep "
                        "only what is new here, or refer back to it in a few words"
                    )
                    break
    return out


def undeveloped_problems(paper: Paper, tree: ManuscriptTree) -> list[str]:
    """A paragraph planned to develop its point in two sentences or more that is left with one:
    a sentence cut or dropped after the paragraph was written leaves a point stated and never
    developed. A paragraph planned as one sentence (a transition, a declaration, an enumeration)
    keeps it."""
    out = []
    for _, node in tree.paragraphs():
        para = paper.paragraph(node.paragraph_id)
        if para is None or node.state == "author" or node.single_sentence:
            continue
        if len(para.sentences) == 1 and len(node.sentences) >= 2:
            out.append(
                f"{node.paragraph_id}: one sentence does not develop a point; its plan has "
                f"{len(node.sentences)}: keep a sentence that develops it, or join the paragraph "
                "to the one it serves"
            )
    return out


def point_problems(paper: Paper, tree: ManuscriptTree) -> list[str]:
    """Each paragraph's point where its planned shape puts it: in its first sentence, or, when it
    builds to its point, in the last sentence before the research it leaves open (11.1-11.2).
    A paragraph that no longer states its point, or states none at all, is point-nowhere."""
    out = []
    for _, node in tree.paragraphs():
        para = paper.paragraph(node.paragraph_id)
        if para is None or node.state == "author" or not para.sentences:
            continue
        if node.point is None:
            # Planned with no statement: a paragraph on prior work makes its point in a topic
            # sentence that cites them.
            said = any(s.statements for s in para.sentences)
            if not said and not CITED.search(para.sentences[0].text) and not node.single_sentence:
                out.append(
                    f"{node.paragraph_id}: the paragraph makes no point: no sentence states a "
                    "statement and its first cites no source; open it with the point it makes"
                )
            continue
        at = [n for n, s in enumerate(para.sentences) if node.point in s.statements]
        if not at:
            out.append(
                f"{node.paragraph_id}: the paragraph no longer states its point ({node.point}); "
                "a paragraph without its point is point-nowhere: say it again where its shape "
                "puts it, or move the paragraph's other sentences to the paragraph they serve"
            )
            continue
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
    take what they read as known (Schimel, 12.1-12.3, 15.1.1). While a section before the one
    that uses it is still being written, nobody can tell its first use: Related work, written
    beside the Introduction, was sent back twice for a term the Introduction defines (COIL run
    52a0fa62). The whole paper is held to it once every section stands."""
    out = []
    unwritten: set[str] = set()
    open_before = False
    for section in paper.sections:
        if open_before:
            unwritten |= {p.paragraph_id for p in section.paragraphs}
        open_before = open_before or not section.paragraphs
    for term in define:
        sid, s = _first_use(paper, frame, term)
        if sid is not None and sid.rpartition(".s")[0] in unwritten:
            continue
        if s is not None and craft.has_term(" ".join(plain(s.text).split()[:7]), term):
            out.append(
                f"{sid}: “{term}” is first used in the sentence's opening, as if readers knew it; "
                "define it at the end of the sentence where it first appears"
            )
    return out


def planned_definition_problems(
    section: WrittenSection, tree: ManuscriptTree, frame: Frame
) -> list[str]:
    """Where the plan has a sentence of this section define a term, that sentence uses the term,
    not in its opening, and no sentence before it in the section opens on the term (Schimel,
    12.1-12.3, 15.1.1): what a sentence opens on is taken as known. Code's own sentences define
    what they write."""
    node = next((x for x in tree.sections if x.template == section.section_id), None)
    if node is None:
        return []
    opening = [
        (_sid(p.paragraph_id, n), s)
        for p in section.paragraphs
        for n, s in enumerate(p.sentences, start=1)
    ]
    order = [sid for sid, _ in opening]
    out = []
    for planned in node.paragraphs:
        written = next(
            (p for p in section.paragraphs if p.paragraph_id == planned.paragraph_id), None
        )
        if written is None or len(written.sentences) != len(planned.sentences):
            continue
        for n, (plan, s) in enumerate(zip(planned.sentences, written.sentences, strict=True), 1):
            sid = _sid(planned.paragraph_id, n)
            for use in plan.terms:
                if use.placement != "define" or frame.trusted(s):
                    continue
                term = use.term
                if not craft.has_term(s.text, term):
                    out.append(
                        f"{sid}: the plan has this sentence define “{term}”, where the reader "
                        "first meets it; use the term and say what it means"
                    )
                elif craft.has_term(" ".join(plain(s.text).split()[:7]), term):
                    out.append(
                        f"{sid}: “{term}” is defined here but stands in the sentence's opening, "
                        "as if readers knew it; end the sentence on it"
                    )
                for before, x in opening[: order.index(sid)]:
                    if craft.has_term(" ".join(plain(x.text).split()[:7]), term):
                        out.append(
                            f"{before}: opens on “{term}” before {sid} defines it; define it "
                            "where the reader first meets it, or open on something else"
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
