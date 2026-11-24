"""The paper as a reader gets it: Markdown for the Platform, LaTeX and BibTeX for the PDF.

Marks become values, figure and table numbers, and citations. Figures and tables are numbered in
the order the text first names them, and placed after the paragraph that first does.
"""

from __future__ import annotations

import re
from collections.abc import Callable

from logos_writing.evidence import Entry
from logos_writing.exhibits import Table
from logos_writing.journal import JournalProfile
from logos_writing.paper import Paper
from logos_writing.sources import Source
from logos_writing.tokens import CITE, MINUS, TOKEN, render, render_value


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


def _short_authors(source: Source) -> str:
    families = [a.split(",")[0] for a in source.authors] or [source.title.split(":")[0]]
    if len(families) == 1:
        return families[0]
    if len(families) == 2:
        return f"{families[0]} and {families[1]}"
    return f"{families[0]} et al."


def author_year(sources: dict[str, Source]) -> Callable[[list[str]], str]:
    def cite(keys: list[str]) -> str:
        parts = [f"{_short_authors(sources[k])}, {sources[k].year or 'n.d.'}" for k in keys]
        return "(" + "; ".join(parts) + ")"

    return cite


def cited_keys(paper: Paper) -> list[str]:
    keys: list[str] = []
    for _, text in paper.texts():
        for m in CITE.finditer(text):
            keys += [k.strip().lstrip("@") for k in m[1].split(";")]
    return list(dict.fromkeys(keys))


# ---------- Markdown ----------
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
            source.pages and f"pp. {source.pages.replace('--', '–')}",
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
    by_key = {s.key: s for s in sources}
    labels = numbering(paper, set(tables) | set(figures))
    cite = author_year(by_key)
    view = dict(ledger)

    def show(text: str) -> str:
        text = polish(text)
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
        f"**Keywords:** {', '.join(paper.keywords)}",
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
    cite = author_year({s.key: s for s in sources})
    view = dict(ledger)
    return lambda text: render(polish(text), view, labels, cite)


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


def paragraph_latex(text: str, ledger: dict[str, Entry], labels: dict[str, str]) -> str:
    """A paragraph with its marks: values printed, citations as \\citep, figures as \\ref."""
    slots: list[str] = []

    def keep(tex: str) -> str:
        slots.append(tex)
        return f"\x00{len(slots) - 1}\x00"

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
    appendix: list[tuple[str, str, str]] | None = None,
) -> str:
    """The LaTeX source; ``banner`` is the line a draft opens with, boxed above the title (inside
    the title block: ``\\maketitle`` starts a new page after anything set before it). ``appendix``
    lists the figures the text does not name as (label, caption, image file); LaTeX includes the
    PDF beside each image."""
    labels = numbering(paper, set(tables) | set(figures))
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
            body += [paragraph_latex(polish(p.text), ledger, labels), ""]
            for key in after.get(p.paragraph_id, []):
                if key in tables:
                    body += [table_latex(tables[key]), ""]
                elif key in figure_files:
                    body += [figure_latex(key, figures[key], figure_files[key]), ""]
    for section in paper.back_matter:
        body.append(f"\\section*{{{escape(section.heading)}}}")
        body += [paragraph_latex(polish(p.text), ledger, labels) + "\n" for p in section.paragraphs]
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
            r"\ifPDFTeX\usepackage[T1]{fontenc}\usepackage{lmodern}\else\usepackage{fontspec}\fi",
            r"\usepackage{amsmath,amssymb}",
            r"\usepackage{booktabs,graphicx}",
            f"\\usepackage[{natbib}]{{natbib}}",
            r"\usepackage[hidelinks]{hyperref}",
            f"\\title{{{boxed}{paragraph_latex(polish(paper.title), ledger, labels)}}}",
            # Who wrote it is the authors' to fill; a blind version drops the line.
            AUTHOR_BLOCK,
            r"\date{}",
            r"\begin{document}",
            r"\maketitle",
            r"\begin{abstract}",
            paragraph_latex(polish(paper.abstract), ledger, labels),
            r"\end{abstract}",
            f"\\noindent\\textbf{{Keywords:}} {escape(', '.join(paper.keywords))}",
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
    r"\author{"
    + escape(
        "[[To be completed by the authors: names, affiliations where the work was done, ORCID, "
        "and the corresponding author with email]]"
    )
    + "}"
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
