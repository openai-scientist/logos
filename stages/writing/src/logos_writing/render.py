"""The paper as a reader gets it: Markdown for the Platform, LaTeX and BibTeX for the PDF.

Marks become values, figure and table numbers, and citations. Figures and tables are numbered in
the order the text first names them, and placed after the paragraph that first does.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import replace

from logos_writing.evidence import Entry
from logos_writing.exhibits import Table
from logos_writing.journal import JournalProfile
from logos_writing.paper import Paper
from logos_writing.sources import Source, short_authors
from logos_writing.style import FUNCTION_WORDS
from logos_writing.tokens import (
    CITE,
    MINUS,
    TOKEN,
    before_marks,
    printed,
    render,
)

#: The paper's typeface: STIX Two Text and STIX Two Math under XeTeX (as Tectonic runs), the
#: stix2 package under pdfTeX.
STIX = (
    r"\ifPDFTeX\usepackage[T1]{fontenc}\usepackage{stix2}\else\usepackage{unicode-math}"
    r"\setmainfont{STIXTwoText}[Extension=.otf,UprightFont=*-Regular,BoldFont=*-Bold,"
    r"ItalicFont=*-Italic,BoldItalicFont=*-BoldItalic]\setmathfont{STIXTwoMath-Regular.otf}\fi"
)


#: The font of the scripts STIX Two does not hold (Chinese, Japanese, Korean), under XeTeX only
#: and only when the system has it (``fonts-noto-cjk`` in the image).
CJK = (
    r"\ifXeTeX\IfFontExistsTF{Noto Serif CJK KR}{\usepackage{xeCJK}"
    r"\setCJKmainfont{Noto Serif CJK KR}}{}\fi"
)
#: A character of those scripts.
CJK_CHAR = re.compile(r"[\u1100-\u11ff\u2e80-\u9fff\uac00-\ud7af\uf900-\ufaff]")


def needs_cjk(paper: Paper, sources: Iterable[Source]) -> bool:
    """Whether the paper or a source it may list holds a character STIX Two lacks."""
    text = paper.model_dump_json() + " ".join(
        " ".join([*(s.authors or []), s.title or "", s.venue or ""]) for s in sources
    )
    return bool(CJK_CHAR.search(text))


#: An abbreviation introduced after its long form: "mean absolute error (MAE)", "neural basis
#: expansion analysis for time series (N-BEATS)", "receiver operating characteristic area under
#: the curve (ROC AUC)". Two capitals at least, so a hypothesis's or an analysis's id ("(H1)") is
#: not taken for one; one of several words is all capitals, so "(Supplementary Table S8)" is not.
INTRODUCED = re.compile(
    r"(?<=[a-z0-9])\s+\(((?=(?:[^()]*?[A-Z]){2})[A-Z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)*"
    r"|[A-Z]{2,}(?: [A-Z]{2,})+)\)"
)
#: An abbreviation in a bracket after itself: "ROC AUC (ROC AUC)".
TWICE = re.compile(r"\b([A-Z]{2,}(?:[ -][A-Z0-9]{2,})*)\s+\(\1\)")
#: Words an abbreviation leaves out of its letters ("analysis for time series").
UNLETTERED = frozenset(["a", "an", "and", "for", "in", "of", "on", "the", "to", "with"])
WORD = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)*|\d+")


def long_form(before: str, abbreviation: str) -> str | None:
    """The words just before an abbreviation that it stands for, read back letter by letter:
    "mean absolute error" for MAE, "Secure Hash Algorithm 256" for SHA-256. An abbreviation of
    several words may take them in another order ("area under the receiver operating
    characteristic curve (ROC AUC)"). None when the words do not spell it, so nothing is taken
    for its long form by guess."""
    letters = [c.lower() for c in abbreviation if c.isalpha()]
    several = " " in abbreviation
    words = list(WORD.finditer(before))
    i, start = len(words) - 1, None
    while i >= 0 and words[i][0].isdigit() and start is None:
        i -= 1  # a number the abbreviation carries ("256")
    while letters and i >= 0:
        w = words[i][0].lower()
        if w[0] == letters[-1]:
            start = i
            letters.pop()
        elif several and w not in UNLETTERED and w[0] in letters:
            start = i
            letters.remove(w[0])
        elif w not in UNLETTERED or start is None:
            return None
        i -= 1
    if letters or start is None:
        return None
    return before[words[start].start() :].strip()


#: How code opens the sentence of a robustness check: "Under the robustness check (bootstrap
#: over courses, 10,000 resamples),".
CHECK_OPENING = re.compile(r"^Under the robustness check(?: \([^)]*\))?,")


def checks_once(paper: Paper) -> Paper:
    """The body as printed, each robustness check described once in a paragraph: a sentence that
    reports the same check as the sentence before it opens "Under the same check," rather than
    saying the check again. The sentences stay as written; only what is printed changes."""
    sections = []
    for sec in paper.sections:
        paragraphs = []
        for p in sec.paragraphs:
            sentences, before = [], None
            for x in p.sentences:
                m = CHECK_OPENING.match(x.text)
                if m and before == m[0]:
                    x = x.model_copy(update={"text": "Under the same check," + x.text[m.end() :]})
                before = m[0] if m else None
                sentences.append(x)
            paragraphs.append(p.model_copy(update={"sentences": sentences}))
        sections.append(sec.model_copy(update={"paragraphs": paragraphs}))
    return paper.model_copy(update={"sections": sections})


def defined_once(paper: Paper) -> Paper:
    """The body as printed, each abbreviation introduced once, where it is first used, and used
    from there on (Gastel and Day: define an abbreviation once, then use it): a later "long form
    (ABBR)" and a later long form alone are printed as "ABBR", as a reader already has it, also
    where its words stand in another order or carry an abbreviation of their own ("receiver
    operating characteristic (ROC) area under the curve (AUC)" after "ROC AUC"); a later
    "(ABBR)" whose long form cannot be read is dropped. The abstract introduces its own, read
    apart from the body. The sentences stay as written; only what is printed changes."""
    seen: set[str] = set()
    spelled: dict[str, re.Pattern[str]] = {}

    def once(text: str) -> str:
        for abbreviation, pattern in spelled.items():
            text = pattern.sub(abbreviation, text)
        # Where its parts were introduced before it, its long form is itself already.
        seen.update(m[1] for m in TWICE.finditer(text))
        text = TWICE.sub(r"\1", text)
        out, at = [], 0
        for m in INTRODUCED.finditer(text):
            before = text[at : m.start()]
            words = long_form(before, m[1])
            if m[1] not in seen:
                # who has met "ROC AUC" has met its parts: COIL's Methods went on to introduce
                # "ROC" and its Results "AUC"
                seen.update([m[1], *m[1].split(" ")])
                if words:
                    # A part of it may carry its own abbreviation: "(ROC)" between two words.
                    own = r"(?:\s+\([A-Z][A-Za-z0-9-]*\))?"
                    body = rf"{own}\s+".join(re.escape(w) for w in words.split())
                    last = "|".join(re.escape(x) for x in [m[1], *m[1].split(" ")])
                    spelled[m[1]] = re.compile(rf"\b{body}\b(?:\s+\((?:{last})\))?", re.I)
                out += [before, m[0]]
            elif words:
                out += [before[: before.rindex(words)], m[1]]
            else:
                # Said again: the bracket goes, and what stands before it stays.
                out.append(before)
            at = m.end()
        return "".join([*out, text[at:]])

    sections = [
        sec.model_copy(
            update={
                "paragraphs": [
                    p.model_copy(
                        update={
                            "sentences": [
                                s.model_copy(update={"text": once(s.text)}) for s in p.sentences
                            ]
                        }
                    )
                    for p in sec.paragraphs
                ]
            }
        )
        for sec in paper.sections
    ]
    return paper.model_copy(update={"sections": sections})


def numbering(paper: Paper, available: set[str]) -> dict[str, str]:
    """``fig:<id>`` -> "Figure n" and ``tab:<id>`` -> "Table n", by first mention."""
    labels: dict[str, str] = {}
    counts = {"fig": 0, "tab": 0}
    for _, text in paper.texts():
        for m in TOKEN.finditer(text):
            key = m[1]
            if key in available and key not in labels:
                kind = key.split(":")[0]
                counts[kind] += 1
                labels[key] = f"{'Figure' if kind == 'fig' else 'Table'} {counts[kind]}"
    return labels


def first_mentions(paper: Paper, labels: dict[str, str]) -> dict[str, list[str]]:
    """paragraph id -> the figures and tables it names first."""
    out: dict[str, list[str]] = {}
    seen: set[str] = set()
    for loc, text in paper.texts():
        for m in TOKEN.finditer(text):
            if m[1] in labels and m[1] not in seen:
                seen.add(m[1])
                out.setdefault(loc, []).append(m[1])
    return out


def year_of(source: Source) -> str:
    """The year the paper prints for a source: its year, or "n.d." for one with no date."""
    return str(source.year or "n.d.")


def cited_as(source: Source) -> str:
    """How the paper names a source in its brackets: "Martins et al., 2023"."""
    return f"{short_authors(source)}, {year_of(source)}"


def author_year(sources: dict[str, Source]) -> Callable[[list[str]], str]:
    def cite(keys: list[str]) -> str:
        parts = [cited_as(sources[k]) for k in keys]
        return "(" + "; ".join(parts) + ")"

    return cite


#: Where a sentence ends: not inside "et al.", "e.g." or "i.e.".
SENTENCE_END = re.compile(r"(?<!\bal)(?<!\be\.g)(?<!\bi\.e)[.!?]\s+(?=[A-Z\[])")
SPACED_CITE = re.compile(r"\s*" + CITE.pattern)


def _named(source: Source, text: str) -> re.Match[str] | None:
    """Where a sentence names a source as its subject, by author and year ("Kaufman et al.
    (2012) described …"): a narrative citation. A source with no date is named with the year
    the paper prints for it ("McKey (n.d.) reported …")."""
    if not source.authors:
        return None
    family = re.escape(source.authors[0].split(",")[0].strip())
    year = re.escape(year_of(source))
    # A possessive ("Kapoor and Narayanan's (2023) review") keeps its words: \citet would drop
    # the "'s".
    return re.search(
        rf"\b{family}(?:\s+et\s+al\.|\s+and\s+[^\s(]+)?(?<!'s)(?<!’s)\s+\({year}\)", text
    )


def _named_bare(source: Source, text: str) -> re.Match[str] | None:
    """Where a sentence names a source by its authors with no year ("agrees with Andika Putra
    et al., who reported …", "Kapoor and Narayanan's review"): group 1 is the name, group 2 a
    possessive "'s" if any."""
    if not source.authors:
        return None
    family = re.escape(source.authors[0].split(",")[0].strip())
    # Two authors are named "A and B"; three or more "A et al." or "A and colleagues", a phrase
    # the year follows whole (v142pf5: "Berens et al. (2019) and colleagues").
    others = (
        r"\s+and\s+[A-Z][\w-]*"
        if len(source.authors) == 2
        else r"\s+et\s+al\.|\s+and\s+[a-z][\w-]*"
        if len(source.authors) > 2
        else r"(?!)"
    )
    return re.search(
        rf"\b((?>{family}(?:{others})?))(['’]s)?(?!\s*\()(?![\w-])",
        text,
    )


#: Citation marks set side by side ("[@a] [@b]").
ADJACENT_CITES = re.compile(CITE.pattern + r"(?:\s*" + CITE.pattern + r")+")


#: A bracket followed by a bracket that points at a table or figure: "(95% interval [a, b])
#: ({{tab:main}})" printed two brackets in a row.
POINTER_AFTER = re.compile(r"\(([^()]*)\)\s+\((\{\{(?:tab|fig):[^}]+\}\})\)")


def joined(text: str) -> str:
    """Citation marks side by side are one bracket, each study once: "[@a] [@b]" printed
    "(Nadeau and Bengio, 2003) (Dunn, 1961)", two brackets in a row. A pointer to a table or
    figure right after a bracket joins it: "(95% interval [a, b]; Table 2)"."""

    def one(m: re.Match[str]) -> str:
        keys = [k.strip().lstrip("@") for part in CITE.findall(m[0]) for k in part.split(";")]
        return "[" + "; ".join(f"@{k}" for k in dict.fromkeys(keys)) + "]"

    return POINTER_AFTER.sub(r"(\1; \2)", ADJACENT_CITES.sub(one, text))


#: A mark of one source where a sentence needs a name: opening the sentence or a clause, or
#: after a word that names nothing, with the clause's words after it ("Specifically, [@feng2026]
#: added …", "and [@martins2023] reported …", v141's Related work).
MARK_AS_SUBJECT = re.compile(
    r"(^|[.!?]\s+|[,;:(—]\s*|\b(?:"
    + "|".join(sorted(FUNCTION_WORDS))
    + r")\s+)\[@([^\];\s]+)\](?=\s+[a-z])"
)
#: Marks set after the stop of the sentence they support ("… estimates. [@realinho2022]").
MARK_AFTER_STOP = re.compile(r"([.!?])\s+(" + CITE.pattern + r")(?=\s+[A-Z]|\s*$)")


def placed_marks(text: str, sources: dict[str, Source]) -> str:
    """Citation marks where the paper's author-year style prints them: a mark set after its
    sentence's stop goes inside the sentence, before the stop; a mark standing as the subject of
    a clause is the source named as the subject, by author and year, which the paper prints as a
    narrative citation (``\\citet``), never a bracket where a name belongs."""
    text = MARK_AFTER_STOP.sub(lambda m: f" {m[2]}{m[1]}", text)

    def name(m: re.Match[str]) -> str:
        source = sources.get(m[2])
        if source is None or not source.authors:
            return m[0]
        return f"{m[1]}{short_authors(source)} ({year_of(source)}) [@{m[2]}]"

    return MARK_AS_SUBJECT.sub(name, text)


def _years_given(text: str, sources: dict[str, Source]) -> tuple[str, set[tuple[int, str]]]:
    """A source a sentence names by its authors with no year, and cites in its own brackets as
    well, named once (v142pf3: "agrees with Andika Putra et al., who reported … (Andika Putra et
    al., 2025)"; L171: "Kapoor and Narayanan's review (Kapoor and Narayanan, 2023)"): the year
    follows the name, so the bracket's key goes. Returns the text and, by the start of each
    sentence, the keys a possessive named, whose bracket key is dropped as well."""
    dropped: set[tuple[int, str]] = set()
    out, at = [], 0
    for end in [e.end() for e in SENTENCE_END.finditer(text)] + [len(text)]:
        sentence = text[at:end]
        cited = [k.strip().lstrip("@") for m in CITE.finditer(sentence) for k in m[1].split(";")]
        for k in dict.fromkeys(cited):
            source = sources.get(k)
            first = CITE.search(sentence)
            bare = _named_bare(source, sentence[: first.start()]) if source and first else None
            if bare is None:
                continue
            year = year_of(source)
            said = f"{bare[1]}{bare[2]} ({year})" if bare[2] else f"{bare[1]} ({year})"
            sentence = sentence[: bare.start()] + said + sentence[bare.end() :]
            if bare[2]:
                dropped.add((len("".join(out)), k))
        out.append(sentence)
        at = end
    return "".join(out), dropped


def narrated(text: str, sources: dict[str, Source]) -> tuple[str, dict[str, str]]:
    """A source is cited once in a sentence: one the sentence already names as its subject, by
    author and year, is dropped from the sentence's brackets, so an author-year paper never
    prints "Kaufman et al. (2012) described … (Kaufman et al., 2012)". Returns the text and, by
    key, the words that name each such source (LaTeX prints them as ``\\citet``)."""
    named: dict[str, str] = {}
    text, dropped = _years_given(placed_marks(joined(text), sources), sources)

    def bracket(m: re.Match[str]) -> str:
        start = max((e.end() for e in SENTENCE_END.finditer(text, 0, m.start())), default=0)
        keys = [k.strip().lstrip("@") for k in m[1].split(";")]
        left = []
        for k in keys:
            hit = _named(sources[k], text[start : m.start()]) if k in sources else None
            if hit:
                named[k] = hit[0]
            elif (start, k) not in dropped:
                left.append(k)
        if len(left) == len(keys):
            return m[0]
        space = m[0][: len(m[0]) - len(m[0].lstrip())]
        return f"{space}[{'; '.join('@' + k for k in left)}]" if left else ""

    return SPACED_CITE.sub(bracket, text), named


def cited_keys(paper: Paper) -> list[str]:
    keys: list[str] = []
    for _, text in paper.texts():
        for m in CITE.finditer(text):
            keys += [k.strip().lstrip("@") for k in m[1].split(";")]
    return list(dict.fromkeys(keys))


# ---------- Markdown ----------
def spelled(
    tables: dict[str, Table], figures: dict[str, str], polish: Callable[[str], str]
) -> tuple[dict[str, Table], dict[str, str]]:
    """The tables and figure titles in the paper's one spelling, as its text is: a term reads
    the same in the text, the tables and the figures."""
    return (
        {
            k: replace(
                t,
                caption=polish(t.caption),
                header=[polish(h) for h in t.header],
                rows=[[polish(c) for c in row] for row in t.rows],
            )
            for k, t in tables.items()
        },
        {k: polish(v) for k, v in figures.items()},
    )


def table_markdown(table: Table, label: str) -> str:
    head = "| " + " | ".join(table.header) + " |"
    rule = "| " + " | ".join("---:" if a == "r" else "---" for a in table.align) + " |"
    body = ["| " + " | ".join(row) + " |" for row in table.rows]
    return "\n".join([f"**{label}.** {table.caption}", "", head, rule, *body])


def reference_markdown(source: Source) -> str:
    authors = "; ".join(source.authors) or "Anonymous"
    venue = ", ".join(
        x
        for x in (
            source.venue,
            source.volume and f"vol. {source.volume}",
            source.pages
            and (
                f"pp. {source.pages.replace('--', '–')}"
                if "-" in source.pages
                else f"article {source.pages}"
            ),
        )
        if x
    )
    link = f"https://doi.org/{source.doi}" if source.doi else source.url
    return f"{authors} ({source.year or 'n.d.'}). {source.title}. {venue}. {link}".replace(
        ". .", "."
    )


def markdown(
    paper: Paper,
    ledger: dict[str, Entry],
    sources: list[Source],
    tables: dict[str, Table],
    figures: dict[str, str],  # fig:<id> -> title
    figure_files: dict[str, str] | None = None,  # fig:<id> -> relative path of its image
    *,
    annotate: bool = False,
    ids: bool = False,
    banner: str | None = None,
    polish: Callable[[str], str] = str,
    appendix: list[tuple[str, str, str]] | None = None,
    listed: Iterable[str] = (),
) -> str:
    """The reader's Markdown. ``listed``: sources the supplementary material names, which the
    references hold beside the ones the text cites. ``annotate`` follows each value with its
    ledger key and each
    paragraph with its id (for review); ``ids`` gives the ids alone, the text as a reader sees it
    (for the editor); ``banner`` is the line a draft opens with; ``polish`` makes the printed text
    one spelling; ``appendix`` lists the figures the text does not name, each as (label, caption,
    image file), after the back matter."""
    paper = checks_once(defined_once(paper))
    by_key = {s.key: s for s in sources}
    labels = numbering(paper, set(tables) | set(figures))
    tables, figures = spelled(tables, figures, polish)
    cite = author_year(by_key)
    view = dict(ledger)

    def show(text: str) -> str:
        text = narrated(polish(text), by_key)[0]
        if not annotate:
            return render(text, view, labels, cite)

        def value(m: re.Match[str]) -> str:
            if m[1] in labels:
                return labels[m[1]]
            return f"{printed(view, m[1], m[2])}\u27e8{m[1]}\u27e9"

        return CITE.sub(
            lambda m: cite([k.strip().lstrip("@") for k in m[1].split(";")]), TOKEN.sub(value, text)
        )

    after = first_mentions(paper, labels)
    out = [f"> **{banner}**", ""] if banner else []
    out += [
        f"# {show(paper.title)}",
        "",
        f"**Abstract.** {show(paper.abstract)}",
        "",
        f"**Keywords:** {', '.join(polish(k) for k in paper.keywords)}",
        "",
    ]
    for section in paper.sections:
        out += [f"## {section.heading}", ""]
        for p in section.paragraphs:
            marked = annotate or ids
            out += [show(p.text) + (f" \u27e8{p.paragraph_id}\u27e9" if marked else ""), ""]
            for key in after.get(p.paragraph_id, []):
                if key in tables:
                    out += [table_markdown(tables[key], labels[key]), ""]
                elif figure_files and key in figure_files:
                    out += [f"![{labels[key]}. {figures[key]}]({figure_files[key]})", ""]
                else:
                    out += [f"*{labels[key]}. {figures[key]}*", ""]
    for section in paper.back_matter:
        out += [f"## {section.heading}", ""]
        out += [show(p.text) + "\n" for p in section.paragraphs]
    if appendix:
        out += ["## Appendix", ""]
        out += [f"![{label}. {caption}]({path})\n" for label, caption, path in appendix]
    cited = [by_key[k] for k in dict.fromkeys([*cited_keys(paper), *listed]) if k in by_key]
    if cited:
        out += ["## References", ""]
        out += [f"- {reference_markdown(s)}" for s in sorted(cited, key=_sort_key)]
    return "\n".join(out).rstrip() + "\n"


def reader_text(
    paper: Paper,
    ledger: dict[str, Entry],
    sources: list[Source],
    available: set[str],
    polish: Callable[[str], str] = str,
) -> Callable[[str], str]:
    """A raw text of the paper as the reader sees it, values, labels and citations printed."""
    labels = numbering(paper, available)
    by_key = {s.key: s for s in sources}
    cite = author_year(by_key)
    view = dict(ledger)
    return lambda text: render(narrated(polish(text), by_key)[0], view, labels, cite)


def _sort_key(source: Source) -> tuple[str, int]:
    return ((source.authors[0] if source.authors else source.title).lower(), source.year or 0)


# ---------- LaTeX ----------
_SPECIAL = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}
_UNICODE = {
    MINUS: "$-$",
    "\u2013": "--",
    "\u2014": "---",
    "\u2018": "`",
    "\u2019": "'",
    "\u201c": "``",
    "\u201d": "''",
    "\u2264": r"$\leq$",
    "\u2265": r"$\geq$",
    "\u00d7": r"$\times$",
    "\u2248": r"$\approx$",
    # Set symbols and arrows the text font lacks ("tuned over alpha ∈ {0.01, 0.1}"): the math
    # font has them.
    "\u2208": r"$\in$",
    "\u2209": r"$\notin$",
    "\u00b1": r"$\pm$",
    "\u2260": r"$\neq$",
    "\u2192": r"$\rightarrow$",
    "\u221e": r"$\infty$",
}


def escape(text: str) -> str:
    out = "".join(_SPECIAL.get(ch, ch) for ch in text)
    for ch, tex in _UNICODE.items():
        out = out.replace(ch, tex)
    return out


#: A long name joined of capitalised words, as a library names a class
#: ("HistGradientBoostingClassifier"): one word to TeX, which cannot break it and lets it run
#: into the margin (v143, Methods). Only the body's running text breaks it.
CAMEL_NAME = re.compile(r"\b[A-Z][a-z0-9]+(?:[A-Z][a-z0-9]+){2,}\b")


def _breakable(m: re.Match) -> str:
    """The name with a break allowed before each of its inner capitals, no hyphen printed."""
    if len(m[0]) < 20:
        return m[0]
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", r"\\allowbreak{}", m[0])


#: Inline math as pandoc reads it: nothing blank inside its two signs, and no digit after the
#: second. Two amounts of money in a paragraph ("$0.30 ... the $0.30 threshold") are not math.
MATH = re.compile(r"(\$(?=[^\s$])[^$]*(?<=[^\s$])\$(?!\d))")


def _inline(text: str) -> str:
    """Markdown inline (emphasis, code, math) to LaTeX; everything else escaped."""
    out = []
    for at, part in enumerate(MATH.split(text)):
        if at % 2:
            out.append(part)  # math passes as written
            continue
        # A code span is found in the text as written: once escaped, a quotation mark is two
        # backticks, and the words between two quotations would be set as code.
        for n, piece in enumerate(re.split(r"`([^`]+)`", part)):
            if n % 2:
                out.append(f"\\texttt{{{escape(piece)}}}")
                continue
            piece = escape(piece)
            piece = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", piece)
            piece = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"\\emph{\1}", piece)
            out.append(piece)
    return "".join(out)


def paragraph_latex(
    text: str,
    ledger: dict[str, Entry],
    labels: dict[str, str],
    sources: dict[str, Source] | None = None,
) -> str:
    """A paragraph with its marks: values printed, citations as \\citep, figures as \\ref; a
    source a sentence names as its subject as \\citet, in place of the words that name it."""
    slots: list[str] = []

    def keep(tex: str) -> str:
        slots.append(tex)
        return f"\x00{len(slots) - 1}\x00"

    text, named = narrated(before_marks(text, ledger), sources or {})
    for key, words in named.items():
        text = text.replace(words, keep(f"\\citet{{{key}}}"))

    def value(m: re.Match[str]) -> str:
        key = m[1]
        if key in labels:
            kind = "Figure" if key.startswith("fig:") else "Table"
            return keep(f"{kind}~\\ref{{{key}}}")
        return keep(escape(printed(ledger, key, m[2])))

    def citation(m: re.Match[str]) -> str:
        keys = ",".join(k.strip().lstrip("@") for k in m[1].split(";"))
        return keep(f"\\citep{{{keys}}}")

    text = CITE.sub(citation, TOKEN.sub(value, text))
    lines = text.split("\n")
    out: list[str] = []
    in_list = False
    for line in lines:
        item = re.match(r"^\s*[-*]\s+(.*)", line)
        if item and not in_list:
            out.append("\\begin{itemize}")
            in_list = True
        if not item and in_list:
            out.append("\\end{itemize}")
            in_list = False
        out.append(("\\item " + _inline(item[1])) if item else _inline(line))
    if in_list:
        out.append("\\end{itemize}")
    # In running text a long class name may break at its inner capitals; a table keeps it whole.
    tex = CAMEL_NAME.sub(_breakable, "\n".join(out))
    return re.sub("\x00(\\d+)\x00", lambda m: slots[int(m[1])], tex)


def set_here(kind: str, lines: list[str]) -> str:
    """A table or figure set where its paragraph ends, in one block that is not broken: a float
    LaTeX moves to the top of a page parts a sentence of the text after it from its other half.
    With the kernel alone (a caption takes its kind from ``\\@captype``): the engine fetches no
    package for it."""
    return "\n".join(
        [
            r"\par\medskip",
            r"\noindent\begin{minipage}{\linewidth}",
            f"\\makeatletter\\def\\@captype{{{kind}}}\\makeatother",
            *lines,
            r"\end{minipage}",
            r"\par\medskip",
        ]
    )


#: The most characters a cell of words asks room for on one line: a longer one wraps. A table is
#: scaled to the page's width, so its widest cell sets the size of its type: one name of 94
#: characters put COIL's two tables in type of under 5 points.
CELL_WORDS = 40


#: The most rows of a table set in place. A longer one takes most of a page, and the place it
#: is named at rarely has that much left: set there, it left three quarters of a page blank.
TALL = 20


def _cell(text: str, wraps: bool) -> str:
    """A cell of a table, wrapped in a column that holds a longer text than ``CELL_WORDS``. The
    kernel's box does it, with no package."""
    if not wraps or len(text) <= CELL_WORDS:
        return escape(text)
    # a character of this type is half an em wide on average
    return f"\\parbox[t]{{{CELL_WORDS / 2:g}em}}{{\\raggedright {escape(text)}\\strut}}"


#: How a tall table is set, and how a table is set that stands after one: only a float keeps its
#: turn behind a float that waits for its page, so the tables come in the order of their numbers
#: (COIL's Table 2, set in place, stood on the page before Table 1).
TALL_FLOAT = r"\begin{table}[tp]"
AFTER_TALL = r"\begin{table}[htp]"


def table_latex(table: Table, after_tall: bool = False) -> str:
    """The table with its caption. ``after_tall``: a tall table comes before it in the text."""
    wraps = [a == "l" for a in table.align]
    head = " & ".join(f"\\textbf{{{escape(h)}}}" for h in table.header) + r" \\"
    body = [
        (r"\midrule" + "\n" if n in table.parts else "")
        + " & ".join(_cell(c, w) for c, w in zip(row, wraps, strict=True))
        + r" \\"
        for n, row in enumerate(table.rows)
    ]
    lines = [
        r"\centering\small",
        f"\\caption{{{escape(table.caption)}}}",
        f"\\label{{{table.key}}}",
        # The class sets no space under a caption that stands above its table.
        r"\vspace{0.4em}",
        # the kernel's gap between two columns is wide beside type this small
        r"\setlength{\tabcolsep}{4pt}",
        # a wide table is set to the page's width; a narrow one keeps the size of its type
        r"\resizebox{\ifdim\width>\textwidth\textwidth\else\width\fi}{!}{%",
        f"\\begin{{tabular}}{{{table.align}}}",
        r"\toprule",
        head,
        r"\midrule",
        *body,
        r"\bottomrule",
        r"\end{tabular}}",
    ]
    if len(table.rows) > TALL:
        # the text goes on where it is named, and the table stands at the head of the next page:
        # never at the head of this one, above a table with a lower number set in its place
        return "\n".join([r"\suppressfloats[t]", TALL_FLOAT, *lines, r"\end{table}"])
    if after_tall:
        return "\n".join([AFTER_TALL, *lines, r"\end{table}"])
    return set_here("table", lines)


#: The packages the supplementary tables need beside the paper's own.
SUPPLEMENT_PREAMBLE = r"\usepackage{longtable,array,lscape}"
#: The characters of a line of prose in a supplementary table: a longer cell wraps.
SUPPLEMENT_PROSE = 40
#: The most characters a column asks room for: a column of long prose is given more of the line
#: than one of short words, or its rows run down the page beside empty cells.
SUPPLEMENT_LONG = 160
#: The longest word a column keeps whole; a longer one (a checksum, a path) breaks the margin.
SUPPLEMENT_WORD = 14
#: The share of a line one character takes in the small type of the tables, a bold one too,
#: and the share the gap between two columns takes.
SUPPLEMENT_CHAR, SUPPLEMENT_SEP = 0.0115, 0.027
#: How much longer a line is on a page turned sideways (the text block's height over its width).
SUPPLEMENT_TURNED = 1.5


#: A word a column cannot hold on one line (a checksum, a path): where it may break. Words
#: joined by hyphens break at their hyphens by themselves ("model-versus-training-prevalence").
UNBROKEN = re.compile(r"(?<![\w./:+])[\w./:+]{40,}(?![\w./:+])")
#: The mark of a place a long word may break at, until the text is LaTeX.
BREAK_HERE = "\u200b"
#: A heading is not left at the foot of a page with its table on the next: room for at least this
#: many lines is asked before it (the kernel's own glue and penalty; no package).
KEEP_LINES = 9
#: The same for a line that leads a table in and stands under no heading of its own.
LEAD_LINES = 7
#: The characters a line of the supplement's running text holds.
PROSE_LINE = 100
#: The most lines asked: a first row taller than most of a page is left to break the page itself.
MOST_LINES = 40
#: The page is ended here, now, when less room is left than what follows needs. A break left for
#: TeX to take later is taken inside the table, whose own page routine then sets its head above
#: the heading.
ROOM = (
    "\\par\\penalty-100\\ifdim\\dimexpr\\pagegoal-\\pagetotal\\relax<%d\\baselineskip\\newpage\\fi"
)
#: How every such line begins, whatever room it asks.
ROOM_ASKED = ROOM.split("%d")[0]


#: The two hyphens that open an option of a command ("--onehot"), at the start of a word: in
#: running text LaTeX sets them as one dash, and the command no longer runs as copied. Only
#: there: two hyphens inside a word or a range of pages are a dash, and stay one.
OPTION = re.compile(r"(?<![\w-])--(?=[A-Za-z])")


def _breaking(cell: str) -> str:
    """A cell whose long unbroken words (a checksum, a path) may break every eight characters:
    a column is narrower than such a word, which would run past the margin."""
    return UNBROKEN.sub(
        lambda m: BREAK_HERE.join(m[0][i : i + 8] for i in range(0, len(m[0]), 8)), cell
    )


def lines_of(cells: list[str], widths: list[float]) -> int:
    """The lines a row takes, from the characters each of its columns holds on one."""
    return max(
        -(-len(c) // max(1, int(w))) for c, w in zip([*cells, " "], [*widths, 1], strict=False)
    )


def supplement_latex(markdown: str, polish: Callable[[str], str] = str) -> str:
    """The supplementary material (``package.supplement.supplementary``, Markdown) as LaTeX set
    after the references: each heading a heading, each table a table that breaks across pages
    with columns of equal width whose text wraps, every other line a paragraph. ``polish`` puts
    it in the paper's one spelling, as the text is; a cell in quotation marks is a source's own
    words and keeps them."""

    def spelled(text: str) -> str:
        if text.startswith("“") and text.endswith("”"):
            return text
        # One spelling, and no more: a word the paper's text writes in lower case inside a
        # sentence may be a name here (the column "Course"), which keeps its capital.
        was, now = text.split(" "), polish(text).split(" ")
        if len(was) != len(now):
            return " ".join(now)
        return " ".join(a if a.lower() == b.lower() else b for a, b in zip(was, now, strict=True))

    out = [r"\clearpage", r"\section*{Supplementary material}", r"\footnotesize"]
    lines = markdown.splitlines()
    i = 0
    head_at: int | None = None  # where the open heading stands in ``out``, until a table follows
    room_at: int | None = None  # where the room for the next table is asked
    above = 0  # the lines set between that place and the table
    while i < len(lines):
        line = lines[i].strip()
        if not line or line.startswith("# "):
            i += 1
        elif line.startswith("## "):
            head_at = room_at = len(out)
            above = 3
            out += [
                ROOM % KEEP_LINES,
                f"\\subsection*{{{_inline(spelled(line[3:]))}}}",
                "",
            ]
            i += 1
        elif line.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(set(c) <= set("-: ") for c in cells):
                    rows.append(cells)
                i += 1
            if not rows:
                continue
            n = max(len(r) for r in rows)
            column = [[r[j] if j < len(r) else "" for r in rows] for j in range(n)]
            # A column is never narrower than its longest word (a heading in bold, an id), and
            # the room left goes to the columns that hold prose, by how much each holds.
            word = [max((len(w) for c in col for w in c.split()), default=1) for col in column]
            word = [min(w, SUPPLEMENT_WORD) for w in word]
            prose = [
                max(0, min(SUPPLEMENT_LONG, max((len(c) for c in col[1:]), default=0)) - w)
                for col, w in zip(column, word, strict=True)
            ]
            # A table whose columns' words alone overrun the page is set on a page turned
            # sideways, where a line is longer by the page's proportions.
            turned = sum(word) * SUPPLEMENT_CHAR > 1 - n * SUPPLEMENT_SEP
            scale = SUPPLEMENT_TURNED if turned else 1.0
            least = [w * SUPPLEMENT_CHAR / scale for w in word]
            left = max(0.0, 1 - n * SUPPLEMENT_SEP / scale - sum(least))
            share = [left * x / sum(prose) if sum(prose) else left / n for x in prose]
            cols = "".join(
                f">{{\\raggedright\\arraybackslash}}p{{{a + b:.4f}\\linewidth}}"
                for a, b in zip(least, share, strict=True)
            )

            def row(cells: list[str], bold: bool = False, n: int = n) -> str:
                cells = [*cells, *[""] * (n - len(cells))]
                said = [
                    OPTION.sub(
                        "-{}-", _inline(_breaking(spelled(c))).replace(BREAK_HERE, r"\allowbreak{}")
                    )
                    for c in cells
                ]
                shown = [f"\\textbf{{{c}}}" if bold and c else c for c in said]
                return " & ".join(shown) + r" \\"

            # Rows of prose that wraps are set apart, or one row's last line reads on into the
            # next row's first.
            wraps = any(len(c) > SUPPLEMENT_PROSE for r in rows[1:] for c in r)
            body = [row(r) for r in rows[1:]]
            table = [
                f"\\begin{{longtable}}{{@{{}}{cols}@{{}}}}",
                r"\toprule",
                row(rows[0], bold=True),
                r"\midrule",
                r"\endhead",
                *([x for r in body for x in (r, r"\addlinespace")][:-1] if wraps else body),
                r"\bottomrule",
                r"\end{longtable}",
            ]
            if room_at is not None and rows[1:]:
                # a row does not break: its table begins on the next page, and the heading stays
                # behind, unless room is asked for the heading, the table's head and that row
                widths = [
                    (a + b) * scale / SUPPLEMENT_CHAR for a, b in zip(least, share, strict=True)
                ]
                need = above + sum(lines_of(r, widths) for r in rows[:2]) + 3
                least_room = KEEP_LINES if head_at is not None else LEAD_LINES
                out[room_at] = ROOM % min(max(need, least_room), MOST_LINES)
            if turned and head_at is not None:
                # A turned table starts a page: its heading and the lines under it go with it.
                out[head_at:] = [r"\begin{landscape}", *out[head_at + 1 :], *table]
                out += [r"\end{landscape}", ""]
            elif turned:
                out += [r"\begin{landscape}", *table, r"\end{landscape}", ""]
            else:
                out += [*table, ""]
            head_at = room_at = None
        else:
            following = next((x.strip() for x in lines[i + 1 :] if x.strip()), "")
            if head_at is None and following.startswith("|"):
                room_at, above = len(out), 0
                out.append(ROOM % LEAD_LINES)
            above += 1 + len(line) // PROSE_LINE
            out += [OPTION.sub("-{}-", _inline(spelled(line))), ""]
            i += 1
    return "\n".join([*out, r"\normalsize"])


def figure_latex(key: str, title: str, path: str) -> str:
    return set_here(
        "figure",
        [
            r"\centering",
            f"\\includegraphics[width=0.92\\linewidth]{{{path}}}",
            f"\\caption{{{escape(title)}}}",
            f"\\label{{{key}}}",
        ],
    )


def latex(
    paper: Paper,
    ledger: dict[str, Entry],
    tables: dict[str, Table],
    figures: dict[str, str],
    figure_files: dict[str, str],
    profile: JournalProfile,
    bib_name: str = "references",
    banner: str | None = None,
    polish: Callable[[str], str] = str,
    sources: list[Source] = (),
    appendix: list[tuple[str, str, str]] | None = None,
    supplement: str | None = None,
    listed: Iterable[str] = (),
) -> str:
    """The LaTeX source; ``listed``: sources the supplementary material names, set in the
    references though no sentence cites them. ``banner`` is the line a draft opens with, boxed
    above the title (inside
    the title block: ``\\maketitle`` starts a new page after anything set before it). ``appendix``
    lists the figures the text does not name as (label, caption, image file); LaTeX includes the
    PDF beside each image. ``supplement``: the supplementary material as Markdown, set after
    the references so the one file a reader is handed holds the tables the text names."""
    paper = checks_once(defined_once(paper))
    labels = numbering(paper, set(tables) | set(figures))
    tables, figures = spelled(tables, figures, polish)
    by_key = {s.key: s for s in sources}
    boxed = (
        f"{{\\normalsize\\fbox{{\\parbox{{\\dimexpr\\textwidth-2\\fboxsep-2\\fboxrule\\relax}}"
        f"{{\\centering\\textbf{{{escape(banner)}}}}}}}}}\\\\[1.5em]"
        if banner
        else ""
    )
    after = first_mentions(paper, labels)
    body: list[str] = []
    tall = False  # whether a tall table stands before this place
    for section in paper.sections:
        body.append(f"\\section{{{escape(section.heading)}}}")
        for p in section.paragraphs:
            body += [paragraph_latex(polish(p.text), ledger, labels, by_key), ""]
            for key in after.get(p.paragraph_id, []):
                if key in tables:
                    body += [table_latex(tables[key], tall), ""]
                    tall = tall or len(tables[key].rows) > TALL
                elif key in figure_files:
                    body += [figure_latex(key, figures[key], figure_files[key]), ""]
    for section in paper.back_matter:
        body.append(f"\\section*{{{escape(section.heading)}}}")
        body += [
            paragraph_latex(polish(p.text), ledger, labels, by_key) + "\n"
            for p in section.paragraphs
        ]
    if appendix:
        # the appendix numbers its figures A1, A2, ...: the counter restarts after the text's
        body += [
            r"\section*{Appendix}",
            r"\renewcommand{\thefigure}{A\arabic{figure}}",
            r"\setcounter{figure}{0}",
            "",
        ]
        for _, caption, path in appendix:
            pdf = path.removesuffix(".png") + ".pdf"
            body += [
                r"\begin{figure}[h]",
                r"\centering",
                f"\\includegraphics[width=\\linewidth]{{{pdf}}}",
                f"\\caption{{{escape(caption)}}}",
                r"\end{figure}",
                "",
            ]
    options = ",".join(profile.class_options)
    natbib = "round,authoryear" if profile.citation_style == "author_year" else "numbers,square"
    style = "plainnat" if profile.citation_style == "author_year" else "unsrtnat"
    uncited = [k for k in dict.fromkeys(listed) if k not in set(cited_keys(paper))]
    bibliography = (
        [
            *([f"\\nocite{{{','.join(uncited)}}}"] if uncited else []),
            f"\\bibliographystyle{{{style}}}",
            f"\\bibliography{{{bib_name}}}",
        ]
        if cited_keys(paper) or uncited
        else []
    )
    return "\n".join(
        [
            f"\\documentclass[{options}]{{{profile.documentclass}}}",
            r"\usepackage[margin=2.5cm]{geometry}",
            r"\usepackage{iftex}",
            r"\usepackage{amsmath}",
            # STIX Two, the typeface made for scientific publishing, in the text and the
            # mathematics alike: the page the researcher reads on screen is set in it too.
            STIX,
            # A name in a script STIX Two does not hold (a Korean author of a source) is set in
            # a font that holds it, when the paper has one: C01's PDF printed 임진수 as boxes.
            *([CJK] if needs_cjk(paper, sources) else []),
            r"\usepackage{booktabs,graphicx}",
            *([SUPPLEMENT_PREAMBLE] if supplement else []),
            f"\\usepackage[{natbib}]{{natbib}}",
            r"\usepackage[hidelinks]{hyperref}",
            # A tall table shares its page with the text: the kernel gives one that takes over
            # seven tenths of a page a page of its own, the rest of it blank.
            r"\renewcommand{\topfraction}{0.9}\renewcommand{\textfraction}{0.05}",
            r"\renewcommand{\floatpagefraction}{0.9}",
            # A line that cannot be broken well (a long hyphenated word at its end) takes more
            # space between its words and stays inside the margin.
            r"\setlength{\emergencystretch}{3em}",
            # A word in capitals is a name (a journal's, an acronym): it is not broken at a line's
            # end ("JU-RNAL").
            r"\uchyph=0",
            f"\\title{{{boxed}{paragraph_latex(polish(paper.title), ledger, labels, by_key)}}}",
            # Who wrote it is the authors' to fill; a blind version drops the line.
            author_block(paper.byline),
            r"\date{}",
            r"\begin{document}",
            r"\maketitle",
            r"\begin{abstract}",
            paragraph_latex(polish(paper.abstract), ledger, labels, by_key),
            r"\end{abstract}",
            "\\noindent\\textbf{Keywords:} " + escape(", ".join(polish(k) for k in paper.keywords)),
            "",
            *body,
            *bibliography,
            *([supplement_latex(supplement, polish)] if supplement else []),
            r"\end{document}",
            "",
        ]
    )


#: The authors, their affiliations, ORCID and the corresponding author: never filled by the
#: system.
# The title block sets the author in a box of one line; a paragraph box lets it wrap.
AUTHOR_OPEN, AUTHOR_CLOSE = r"\author{\parbox{\linewidth}{\centering ", "}}"
AUTHOR_BLOCK = (
    AUTHOR_OPEN
    + escape(
        "[[To be completed by the authors: names, affiliations where the work was done, ORCID, "
        "and the corresponding author with email]]"
    )
    + AUTHOR_CLOSE
)
#: What the version for reviewers adds: double spacing, line numbers, exhibits at the end.
REVIEW_PREAMBLE = (
    r"\usepackage{setspace}\doublespacing"
    "\n"
    r"\usepackage{lineno}\linenumbers"
    "\n"
    r"\usepackage[nomarkers]{endfloat}"
)


def review_version(tex: str) -> str:
    """The LaTeX source for reviewers: double-spaced, its lines numbered, exhibits at the end."""
    return tex.replace(r"\title{", REVIEW_PREAMBLE + "\n" + r"\title{", 1)


def author_block(byline: str = "") -> str:
    """The author line of the title block: the authors' own byline when they gave one, else the
    placeholder that asks for it."""
    if not byline.strip():
        return AUTHOR_BLOCK
    return AUTHOR_OPEN + escape(" ".join(byline.split())) + AUTHOR_CLOSE


def blind_version(tex: str) -> str:
    """The LaTeX source with no author block, for blind review."""
    lines = tex.split("\n")
    for n, line in enumerate(lines):
        if line.startswith(AUTHOR_OPEN) and line.endswith(AUTHOR_CLOSE):
            return "\n".join(lines[:n] + lines[n + 1 :])
    return tex


def _bib_field(value: str) -> str:
    return escape(value).replace(r"\{", "{").replace(r"\}", "}") if value else value


def bibtex(sources: list[Source], keys: list[str]) -> str:
    """The BibTeX entries of the cited sources, built from the records the sources returned."""
    by_key = {s.key: s for s in sources}
    out = []
    for key in keys:
        s = by_key.get(key)
        if s is None:
            continue
        venue_field = {"article": "journal", "inproceedings": "booktitle"}.get(
            s.kind, "howpublished"
        )
        fields = {
            "author": " and ".join(s.authors),
            "title": "{" + s.title + "}" if s.title else "",
            venue_field: s.venue,
            "year": str(s.year or ""),
            "volume": s.volume,
            "number": s.issue,
            "pages": s.pages,
            "publisher": s.publisher if s.kind == "book" else "",
            "doi": s.doi,
            # The bibliography style prints no doi for a work of the kind "misc" (a record of a
            # repository): its link is given as the url, which that kind prints.
            "url": s.url if not s.doi else (f"https://doi.org/{s.doi}" if s.kind == "misc" else ""),
            "eprint": s.arxiv,
            "archiveprefix": "arXiv" if s.arxiv else "",
        }
        body = ",\n".join(
            f"  {name} = {{{value if name in ('doi', 'url', 'eprint') else _bib_field(value)}}}"
            for name, value in fields.items()
            if value
        )
        out.append(f"@{s.kind}{{{key},\n{body}\n}}")
    return "\n\n".join(out) + "\n"
