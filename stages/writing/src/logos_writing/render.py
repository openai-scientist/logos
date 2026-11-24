"""The paper as a reader gets it: Markdown for the Platform, LaTeX and BibTeX for the PDF.

Marks become values, figure and table numbers, and citations. Figures and tables are numbered in
the order the text first names them, and placed after the paragraph that first does.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import replace

from logos_writing.evidence import Entry
from logos_writing.exhibits import Table
from logos_writing.journal import JournalProfile
from logos_writing.paper import Paper
from logos_writing.sources import Source, short_authors
from logos_writing.tokens import CITE, MINUS, TOKEN, render, render_value

#: The paper's typeface: STIX Two Text and STIX Two Math under XeTeX (as Tectonic runs), the
#: stix2 package under pdfTeX.
STIX = (
    r"\ifPDFTeX\usepackage[T1]{fontenc}\usepackage{stix2}\else\usepackage{unicode-math}"
    r"\setmainfont{STIXTwoText}[Extension=.otf,UprightFont=*-Regular,BoldFont=*-Bold,"
    r"ItalicFont=*-Italic,BoldItalicFont=*-BoldItalic]\setmathfont{STIXTwoMath-Regular.otf}\fi"
)


#: An abbreviation introduced after its long form: "mean absolute error (MAE)", "neural basis
#: expansion analysis for time series (N-BEATS)". Two capitals at least, so a hypothesis's or an
#: analysis's id ("(H1)") is not taken for one.
INTRODUCED = re.compile(
    r"(?<=[a-z0-9])\s+\(((?=(?:[^()]*?[A-Z]){2})[A-Z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)*)\)"
)
#: Words an abbreviation leaves out of its letters ("analysis for time series").
UNLETTERED = frozenset(["a", "an", "and", "for", "in", "of", "on", "the", "to", "with"])
WORD = re.compile(r"[A-Za-z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)*|\d+")


def long_form(before: str, abbreviation: str) -> str | None:
    """The words just before an abbreviation that it stands for, read back letter by letter:
    "mean absolute error" for MAE, "Secure Hash Algorithm 256" for SHA-256. None when the words
    do not spell it, so nothing is taken for its long form by guess."""
    letters = [c.lower() for c in abbreviation if c.isalpha()]
    words = list(WORD.finditer(before))
    i, k, start = len(words) - 1, len(letters) - 1, None
    while i >= 0 and words[i][0].isdigit() and start is None:
        i -= 1  # a number the abbreviation carries ("256")
    while k >= 0 and i >= 0:
        w = words[i][0]
        if w[0].lower() == letters[k]:
            start, k = i, k - 1
        elif w.lower() not in UNLETTERED or start is None:
            return None
        i -= 1
    if k >= 0 or start is None:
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
    (ABBR)" and a later long form alone are printed as "ABBR", as a reader already has it; a
    later "(ABBR)" whose long form cannot be read is dropped. The abstract introduces its own,
    read apart from the body. The sentences stay as written; only what is printed changes."""
    seen: set[str] = set()
    spelled: dict[str, re.Pattern[str]] = {}

    def once(text: str) -> str:
        for abbreviation, pattern in spelled.items():
            text = pattern.sub(abbreviation, text)

        def keep(m: re.Match[str]) -> str:
            if m[1] in seen:
                return ""
            seen.add(m[1])
            words = long_form(text[: m.start()], m[1])
            if words:
                body = r"\s+".join(re.escape(w) for w in words.split())
                spelled[m[1]] = re.compile(rf"\b{body}\b(?:\s+\({re.escape(m[1])}\))?", re.I)
            return m[0]

        return INTRODUCED.sub(keep, text)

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


def cited_as(source: Source) -> str:
    """How the paper names a source in its brackets: "Martins et al., 2023"."""
    return f"{short_authors(source)}, {source.year or 'n.d.'}"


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
    (2012) described …"): a narrative citation."""
    if not source.authors or not source.year:
        return None
    family = re.escape(source.authors[0].split(",")[0].strip())
    return re.search(rf"\b{family}(?:\s+et\s+al\.|\s+and\s+[^\s(]+)?\s+\({source.year}\)", text)


def narrated(text: str, sources: dict[str, Source]) -> tuple[str, dict[str, str]]:
    """A source is cited once in a sentence: one the sentence already names as its subject, by
    author and year, is dropped from the sentence's brackets, so an author-year paper never
    prints "Kaufman et al. (2012) described … (Kaufman et al., 2012)". Returns the text and, by
    key, the words that name each such source (LaTeX prints them as ``\\citet``)."""
    named: dict[str, str] = {}

    def bracket(m: re.Match[str]) -> str:
        start = max((e.end() for e in SENTENCE_END.finditer(text, 0, m.start())), default=0)
        keys = [k.strip().lstrip("@") for k in m[1].split(";")]
        left = []
        for k in keys:
            hit = _named(sources[k], text[start : m.start()]) if k in sources else None
            if hit:
                named[k] = hit[0]
            else:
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
) -> str:
    """The reader's Markdown. ``annotate`` follows each value with its ledger key and each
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
            return f"{render_value(view[m[1]], m[2])}\u27e8{m[1]}\u27e9"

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
    cited = [by_key[k] for k in cited_keys(paper) if k in by_key]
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


def _inline(text: str) -> str:
    """Markdown inline (emphasis, code, math) to LaTeX; everything else escaped."""
    parts = re.split(r"(\$[^$]+\$)", text)
    out = []
    for part in parts:
        if len(part) > 1 and part.startswith("$") and part.endswith("$"):
            out.append(part)  # math passes as written
            continue
        piece = escape(part)
        piece = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", piece)
        piece = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"\\emph{\1}", piece)
        piece = re.sub(r"`([^`]+)`", r"\\texttt{\1}", piece)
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

    text, named = narrated(text, sources or {})
    for key, words in named.items():
        text = text.replace(words, keep(f"\\citet{{{key}}}"))

    def value(m: re.Match[str]) -> str:
        key = m[1]
        if key in labels:
            kind = "Figure" if key.startswith("fig:") else "Table"
            return keep(f"{kind}~\\ref{{{key}}}")
        return keep(escape(render_value(ledger[key], m[2])))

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
    tex = "\n".join(out)
    return re.sub("\x00(\\d+)\x00", lambda m: slots[int(m[1])], tex)


def table_latex(table: Table) -> str:
    head = " & ".join(f"\\textbf{{{escape(h)}}}" for h in table.header) + r" \\"
    body = [" & ".join(escape(c) for c in row) + r" \\" for row in table.rows]
    return "\n".join(
        [
            r"\begin{table}[t]",
            r"\centering\small",
            f"\\caption{{{escape(table.caption)}}}",
            f"\\label{{{table.key}}}",
            r"\resizebox{\textwidth}{!}{%",
            f"\\begin{{tabular}}{{{table.align}}}",
            r"\toprule",
            head,
            r"\midrule",
            *body,
            r"\bottomrule",
            r"\end{tabular}}",
            r"\end{table}",
        ]
    )


def figure_latex(key: str, title: str, path: str) -> str:
    return "\n".join(
        [
            r"\begin{figure}[t]",
            r"\centering",
            f"\\includegraphics[width=0.92\\linewidth]{{{path}}}",
            f"\\caption{{{escape(title)}}}",
            f"\\label{{{key}}}",
            r"\end{figure}",
        ]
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
) -> str:
    """The LaTeX source; ``banner`` is the line a draft opens with, boxed above the title (inside
    the title block: ``\\maketitle`` starts a new page after anything set before it). ``appendix``
    lists the figures the text does not name as (label, caption, image file); LaTeX includes the
    PDF beside each image."""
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
    for section in paper.sections:
        body.append(f"\\section{{{escape(section.heading)}}}")
        for p in section.paragraphs:
            body += [paragraph_latex(polish(p.text), ledger, labels, by_key), ""]
            for key in after.get(p.paragraph_id, []):
                if key in tables:
                    body += [table_latex(tables[key]), ""]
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
    bibliography = (
        [f"\\bibliographystyle{{{style}}}", f"\\bibliography{{{bib_name}}}"]
        if cited_keys(paper)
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
            r"\usepackage{booktabs,graphicx}",
            f"\\usepackage[{natbib}]{{natbib}}",
            r"\usepackage[hidelinks]{hyperref}",
            f"\\title{{{boxed}{paragraph_latex(polish(paper.title), ledger, labels, by_key)}}}",
            # Who wrote it is the authors' to fill; a blind version drops the line.
            AUTHOR_BLOCK,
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
            r"\end{document}",
            "",
        ]
    )


#: The authors, their affiliations, ORCID and the corresponding author: never filled by the
#: system.
AUTHOR_BLOCK = (
    # The title block sets the author in a box of one line; a paragraph box lets it wrap.
    r"\author{\parbox{\linewidth}{\centering "
    + escape(
        "[[To be completed by the authors: names, affiliations where the work was done, ORCID, "
        "and the corresponding author with email]]"
    )
    + "}}"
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


def blind_version(tex: str) -> str:
    """The LaTeX source with no author block, for blind review."""
    return tex.replace(AUTHOR_BLOCK + "\n", "", 1)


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
            "url": s.url if not s.doi else "",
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
