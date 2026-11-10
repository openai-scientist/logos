"""The manuscript as a LaTeX source for tectonic (XeTeX) and a BibTeX file of its references."""

from __future__ import annotations

import hashlib
import re
from urllib.parse import quote

from logos_paper.document import Block, Document, FigureMeta, Reference, Table, plain
from logos_paper.formats import (
    cited_references,
    reference_sentences,
    substitute,
    used_facts,
)

_ESCAPES = {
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
    "\u2013": "--",
    "\u2014": "---",
    "\u2018": "`",
    "\u2019": "'",
    "\u201c": "``",
    "\u201d": "''",
    "\u2265": r"$\geq$",
    "\u2264": r"$\leq$",
    "\u00b1": r"$\pm$",
    "\u00d7": r"$\times$",
    "\u2212": r"$-$",
}
_SECTIONS = {1: "section", 2: "subsection", 3: "subsubsection"}
_PREAMBLE = r"""\documentclass[11pt,a4paper]{article}
\usepackage[margin=2.5cm]{geometry}
\usepackage{graphicx}
\usepackage{array}
\usepackage{booktabs}
\usepackage{longtable}
\usepackage{caption}
\usepackage{xcolor}
\usepackage[colorlinks=true,linkcolor=blue!50!black,citecolor=blue!50!black,urlcolor=blue!50!black]{hyperref}
"""
_SUPPLEMENT = "\n".join(
    [
        r"\clearpage",
        r"\section*{Supplementary material}",
        r"\setcounter{figure}{0}",
        r"\setcounter{table}{0}",
        r"\renewcommand{\thefigure}{S\arabic{figure}}",
        r"\renewcommand{\thetable}{S\arabic{table}}",
    ]
)


def escape(text: str) -> str:
    """``text`` safe in LaTeX text mode."""
    return "".join(_ESCAPES.get(c, c) for c in text)


_ANCHOR_SAFE = re.compile(r"[A-Za-z0-9._:-]+")


def _anchor(kind: str, name: str) -> str:
    """A PDF link name for ``name``: kept when it holds only safe characters, else its safe
    characters and a short hash, so a column name with ``%`` or ``#`` cannot break the source."""
    if _ANCHOR_SAFE.fullmatch(name):
        return f"{kind}:{name}"
    safe = re.sub(r"[^A-Za-z0-9._:-]+", "-", name)
    return f"{kind}:{safe}-{hashlib.sha256(name.encode()).hexdigest()[:8]}"


def _doi_url(doi: str) -> str:
    """The doi.org link of ``doi``, percent-encoded so braces and spaces cannot break the URL."""
    return "https://doi.org/" + quote(doi, safe="/:;()._-").replace("%", r"\%")


_SIGN_SPACE = re.compile(r"(<|>|=|\$\\[lg]eq\$) ")


def _glued(text: str) -> str:
    """Escaped fact text whose comparison sign stays on the line of its number ("< 0.001")."""
    return _SIGN_SPACE.sub(r"\1~", escape(text))


def _breakable(text: str) -> str:
    """Escaped ``text`` that may break after a slash, for source pointers."""
    return escape(text).replace("/", "/\\allowbreak{}")


def _render(document: Document, text: str) -> str:
    """``text`` as LaTeX; links are protected because a caption is a moving argument."""
    rendered = substitute(
        document,
        text,
        literal=escape,
        ref=lambda fact: (
            f"\\protect\\hyperlink{{{_anchor('fact', fact.id)}}}{{{_glued(fact.text)}}}"
        ),
        cite=lambda text, reference: (
            f"\\protect\\hyperlink{{ref:{reference.number}}}{{{escape(text)}}}"
            if reference and reference.number
            else escape(text)
        ),
        fig=lambda slot, text: f"\\protect\\hyperref[fig:{slot}]{{{escape(text)}}}",
        tab=lambda table_id, text: f"\\protect\\hyperref[tab:{table_id}]{{{escape(text)}}}",
    )
    return " ".join(rendered.split())


def _figure(document: Document, figure: FigureMeta) -> str:
    return "\n".join(
        [
            r"\begin{figure}[htbp]",
            r"\centering",
            f"\\includegraphics[width=\\linewidth]{{{figure.files.pdf}}}",
            f"\\caption{{{_render(document, figure.caption)}}}",
            f"\\label{{fig:{figure.slot_id}}}",
            r"\end{figure}",
        ]
    )


_MIN_SHARE = 4  # characters a narrow column counts at least, so a short header still fits
_SHORT_CELL = 8  # characters of a cell that is kept on one line
_MAX_SHARE = 40  # characters a long column counts at most, so it cannot starve the others


#: The characters a line of a table holds at each font size, from the largest; a table takes the
#: largest size at which every column fits its longest word.
_SIZES = ((r"\small", 92), (r"\footnotesize", 106), (r"\scriptsize", 124))


def _columns(wants: list[int], needs: list[int], capacity: int) -> str:
    """Columns that each get room for their longest word (``needs``, which cannot wrap) and
    share the rest of the line in proportion to the room they want (see ``_width``)."""
    count = len(needs)
    spare = max(capacity - sum(needs), 0)
    extra = [
        max(min(max(w, _MIN_SHARE), _MAX_SHARE) - n, 0) for w, n in zip(wants, needs, strict=True)
    ]
    total_extra = sum(extra) or 1
    shares = [n + spare * e / total_extra for n, e in zip(needs, extra, strict=True)]
    total = sum(shares)
    line = f"\\dimexpr\\linewidth-{2 * count}\\tabcolsep\\relax"
    return "".join(
        f">{{\\raggedright\\arraybackslash}}p{{{share / total:.3f}{line}}}" for share in shares
    )


def _width(document: Document, cells: list[str]) -> tuple[int, int]:
    """How much room a column wants (its longest cell up to a cap, plus its longest word) and
    how much it needs (its longest word, which cannot wrap), in characters."""
    want = need = 0
    for cell in cells:
        text = plain(document, cell)
        longest = max((len(w) for w in text.split()), default=0)
        want = max(want, min(len(text), _MAX_SHARE) // 2 + longest + 2)
        # a short cell such as "< 0.001" reads as one word and stays on one line
        need = max(need, (len(text) if len(text) <= _SHORT_CELL else longest) + 1)
    return want, need


def _longtable(columns: str, caption: str, header: str, rows: list[str]) -> str:
    return "\n".join(
        [
            f"\\begin{{longtable}}{{{columns}}}",
            caption,
            r"\toprule",
            header,
            r"\midrule",
            r"\endfirsthead",
            r"\toprule",
            header,
            r"\midrule",
            r"\endhead",
            r"\bottomrule",
            r"\endfoot",
            *rows,
            r"\end{longtable}",
        ]
    )


def _table(document: Document, table: Table) -> str:
    header = " & ".join(escape(c) for c in table.columns) + r" \\"
    caption = f"\\caption{{{_render(document, table.caption)}}}\\label{{tab:{table.id}}}\\\\"
    rows = [" & ".join(_render(document, c) for c in row) + r" \\" for row in table.rows]
    wants, needs = zip(
        *(
            _width(document, [column, *(row[i] for row in table.rows)])
            for i, column in enumerate(table.columns)
        ),
        strict=True,
    )
    size, capacity = next(((s, c) for s, c in _SIZES if sum(needs) + len(needs) <= c), _SIZES[-1])
    lines = [f"{{{size}\\setlength{{\\tabcolsep}}{{3pt}}"]
    lines.append(_longtable(_columns(list(wants), list(needs), capacity), caption, header, rows))
    lines.append("}")
    lines += [f"{{\\footnotesize {_render(document, note)}\\par}}" for note in table.notes]
    return "\n".join(lines)


def _block(document: Document, block: Block) -> str:
    if block.kind == "heading":
        command = _SECTIONS.get(block.level, "subsubsection")
        return f"\\{command}{{{_render(document, block.text)}}}"
    if block.kind == "paragraph":
        return _render(document, block.text)
    if block.kind == "list":
        items = [f"\\item {_render(document, item)}" for item in block.items]
        return "\n".join([r"\begin{itemize}", *items, r"\end{itemize}"])
    if block.kind == "figure":
        return _figure(document, next(f for f in document.figures if f.slot_id == block.ref))
    return _table(document, next(t for t in document.tables if t.id == block.ref))


def _reference_item(reference: Reference) -> str:
    text = " ".join(escape(s) for s in reference_sentences(reference))
    if reference.doi:
        text += f" \\url{{{_doi_url(reference.doi)}}}"
    target = f"\\hypertarget{{ref:{reference.number}}}{{}}"
    return f"\\bibitem[{reference.number}]{{{reference.key}}} {target}{text}"


def _facts_table(document: Document) -> str:
    rows = [
        f"\\hypertarget{{{_anchor('fact', f.id)}}}{{\\texttt{{{_breakable(f.id)}}}}} & "
        f"{escape(f.text)} & "
        f"{_breakable('; '.join(f.sources))} \\\\"
        for f in used_facts(document)
    ]
    if not rows:
        return ""
    total = r"\dimexpr(\linewidth-6\tabcolsep)"
    columns = "".join(
        f">{{\\raggedright\\arraybackslash}}p{{{total}*{share}/10\\relax}}" for share in (3, 2, 5)
    )
    table = _longtable(columns, "", r"Id & Printed & Sources \\", rows)
    return f"\\section*{{Numbers and their sources}}\n{table}"


def latex(document: Document) -> str:
    """A complete ``paper.tex``: blocks, references, then the numbers appendix."""
    body: list[str] = []
    in_supplement = False
    for block in document.blocks:
        if not in_supplement and block.anchor.startswith("supplement"):
            in_supplement = True
            body.append(_SUPPLEMENT)
        body.append(_block(document, block))
    references = cited_references(document)
    if references:
        items = [_reference_item(r) for r in references]
        body.append(r"\section*{References}")
        body.append("\n".join([r"\begin{thebibliography}{99}", *items, r"\end{thebibliography}"]))
    appendix = _facts_table(document)
    if appendix:
        body.append(appendix)
    title = f"\\title{{{_render(document, document.title)}}}\n\\author{{}}\n\\date{{}}"
    head = "\n".join([_PREAMBLE, title, r"\begin{document}", r"\maketitle"])
    return head + "\n\n" + "\n\n".join(body) + "\n\n\\end{document}\n"


def _bib_value(text: str) -> str:
    return text.replace("{", "(").replace("}", ")")


def bibtex(document: Document) -> str:
    """``refs.bib``: one entry for each cited reference."""
    entries = []
    for reference in cited_references(document):
        fields = [f"  title = {{{{{_bib_value(reference.title)}}}}}"]
        if reference.authors:
            names = " and ".join(_bib_value(a) for a in reference.authors)
            fields.append(f"  author = {{{names}}}")
        if reference.year:
            fields.append(f"  year = {{{reference.year}}}")
        if reference.journal:
            fields.append(f"  journal = {{{_bib_value(reference.journal)}}}")
        if reference.doi:
            fields.append(f"  doi = {{{_bib_value(reference.doi)}}}")
        entries.append(f"@article{{{reference.key},\n" + ",\n".join(fields) + "\n}\n")
    return "\n".join(entries)
