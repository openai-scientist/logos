"""The paper as Markdown and as LaTeX for tectonic: sections, the exhibits made from the package
(``exhibits``), the references the literature review kept, and what a reader must know of this
version (``notes``). Pure: the service compiles the LaTeX."""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from typing import Any

from logos_paper.exhibits import LONG, called_in, number, placed, ticks

Json = dict[str, Any]


def markdown(
    title: str, sections: dict[str, str], found: Json, exhibits: Sequence[Json] = (),
    notes: Sequence[str] = (),
) -> str:  # fmt: skip
    out = [f"# {title}", ""]
    for name, body in sections.items():
        out += [f"## {name}", "", body.strip(), ""]
    if exhibits:
        out += ["## Exhibits", ""]
    for x in exhibits:
        out += [f"**{x['id']}.** {x['title']}", ""]
        if x.get("plot") and len(x["rows"]) > DRAWN:
            out += ["(Its curves are drawn in the LaTeX and the PDF of this paper.)", ""]
        elif x["rows"]:
            columns = list(x["rows"][0])
            out += [_row(columns), _row("---" for _ in columns)]
            out += [_row(number(r[c]) for c in columns) for r in x["rows"]]
            out.append("")
            if x.get("plot"):
                out += ["(It is drawn from these rows in the LaTeX and the PDF of this paper.)", ""]
        out += [f"- {u}" for u in x["under"]] + [""] * bool(x["under"])
    out += ["## References", ""]
    out += [f"- [{p['id']}] {_reference(p)}" + (f". doi:{p['doi']}" if p.get("doi") else "")
            for p in found.get("papers") or []]  # fmt: skip
    if methods := methods_cited(found):
        out += [""] * bool(found.get("papers")) + [methods]
    elif not found.get("papers"):
        out.append("None cited.")
    if notes:
        out += ["", "## Notes on this version", "", *[f"- {n}" for n in notes]]
    return "\n".join(out).rstrip() + "\n"


#: the rows of a drawn figure that a text without drawings still prints
DRAWN = 30


def methods_cited(found: Json) -> str | None:
    """The sources of the methods, as the plans name them."""
    named = dict.fromkeys(
        s.strip()
        for d in found.get("designs") or []
        for s in str((d.get("estimator") or {}).get("source") or "").split(";")
    )
    said = "; ".join(s for s in named if re.search(r"\b(?:18|19|20)\d\d\b", s))
    return f"Methods, as the analysis plan names their sources: {said}." if said else None


def _reference(p: Json) -> str:
    """Who wrote a kept paper and when, where the package says it, and its title."""
    names = p.get("authors") or []
    who = ", ".join(names if len(names) < 8 else [*names[:6], "et al"])
    year = f" ({p['year']})" if p.get("year") else ""
    title = p.get("title") or "Untitled"
    return f"{who}{year}. {title}" if who else f"{title}{year}"


def _row(cells) -> str:
    return "| " + " | ".join(" ".join(c.split()).replace("|", "\\|") for c in cells) + " |"


_SPECIAL = {"&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{",
            "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
            "\\": r"\textbackslash{}"}  # fmt: skip


#: the signs the text font has no glyph for
_MATH = {"±": r"$\pm$", "×": r"$\times$", "≤": r"$\le$", "≥": r"$\ge$", "−": r"$-$",
         "≠": r"$\ne$", "≈": r"$\approx$", "→": r"$\to$", "∞": r"$\infty$", "Δ": r"$\Delta$",
         "Ω": r"$\Omega$", "Σ": r"$\Sigma$", "Φ": r"$\Phi$", "√": r"$\surd$",
         "ς": r"$\varsigma$", "ο": "o",
         "α": r"$\alpha$", "β": r"$\beta$", "γ": r"$\gamma$", "δ": r"$\delta$",
         "ε": r"$\varepsilon$", "ζ": r"$\zeta$", "η": r"$\eta$", "θ": r"$\theta$",
         "ι": r"$\iota$", "κ": r"$\kappa$", "λ": r"$\lambda$", "μ": r"$\mu$", "ν": r"$\nu$",
         "ξ": r"$\xi$", "π": r"$\pi$", "ρ": r"$\rho$", "σ": r"$\sigma$", "τ": r"$\tau$",
         "υ": r"$\upsilon$", "φ": r"$\varphi$", "χ": r"$\chi$", "ψ": r"$\psi$",
         "ω": r"$\omega$"}  # fmt: skip


def _escape(text: str) -> str:
    return "".join(_SPECIAL.get(c, c) for c in text)


_FORMULA = re.compile(r"(\\\(.+?\\\)|\\\[.+?\\\])", re.DOTALL)
#: all a formula may use: none of these reads a file or defines anything
_SYMBOLS = frozenset(
    (*"()[],;!|{}", "alpha", "beta", "gamma", "delta", "epsilon", "varepsilon", "theta", "lambda",
     "mu", "nu", "pi", "rho", "sigma", "tau", "phi", "chi", "psi", "omega", "Delta", "Sigma",
     "Omega", "frac", "sqrt", "sum", "bar", "hat", "tilde", "text", "mathrm", "cdot", "times",
     "le", "leq", "ge", "geq", "ne", "neq", "pm", "approx", "sim", "mid", "infty", "left", "right",
     "quad", "log", "exp", "ldots", "dots")
)  # fmt: skip


#: "x_i_j", one index after the other on the same sign
_ARG = r"\s*(?:\{[^{}]*\}|\\[A-Za-z]+|[^\s{}\\])\s*"
_TWICE = re.compile(rf"_{_ARG}(?:\^{_ARG})?_|\^{_ARG}(?:_{_ARG})?\^")


def _formula(text: str) -> bool:
    inner = text[2:-2]
    return (
        set(re.findall(r"\\([A-Za-z]+|.)", inner, re.DOTALL)) <= _SYMBOLS
        # "^^5c" is a backslash to TeX, which reads it before any command
        and inner.isascii() and not set(inner) & set("$%#&~") and "^^" not in inner
        and _closed(re.sub(r"\\[{}]", "", inner))
        # what TeX stops at, and the whole paper with it
        and inner.count(r"\left") == inner.count(r"\right")
        and not re.search(r"\\text(?!\s*\{)|\\text\s*\{[^{}]*[_^]", inner)
        and not _TWICE.search(inner)
    )  # fmt: skip


def _closed(text: str) -> bool:
    """Whether every brace closes one opened before it."""
    depth = 0
    for c in text:
        depth += (c == "{") - (c == "}")
        if depth < 0:
            return False
    return depth == 0


def _inline(text: str) -> str:
    # \text needs a package of its own; \mbox says the same without one
    return "".join(re.sub(r"\\text\s*\{", r"\\mbox{", x) if i % 2 and _formula(x) else _prose(x)
                   for i, x in enumerate(_FORMULA.split(text)))  # fmt: skip


def _breaking(text: str) -> str:
    """A long name without a space, that a line may still break after its signs."""
    return "".join(_inline(c) + (r"\allowbreak{}" if c in "/.-_()" else "") for c in text)


def _prose(text: str) -> str:
    text = _escape(re.sub(r"`([^`]+)`", r"\1", text))  # a column stands as its name
    text = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", text)
    text = re.sub(r"(?<!\*)\*(?!\*)(.+?)\*(?!\*)", r"\\emph{\1}", text)
    return "".join(_MATH.get(c, c) for c in text)


def _body(md: str) -> list[str]:
    out: list[str] = []
    items: list[str] = []
    kind = "itemize"

    def flush() -> None:
        if items:
            out.extend([f"\\begin{{{kind}}}", *[f"\\item {{}}{i}" for i in items],
                        f"\\end{{{kind}}}"])  # fmt: skip
            items.clear()

    for line in _FORMULA.sub(lambda m: " ".join(m.group().split()), md).splitlines():
        stripped = line.strip()
        if item := re.match(r"(?:[-*]|(\d+)[.)])\s+(.+)", stripped):
            if kind != (now := "enumerate" if item[1] else "itemize"):
                flush()
                kind = now
            items.append(_inline(item[2]))
            continue
        flush()
        if heading := re.match(r"(#{3,6})\s+(.+)", stripped):
            level = "subsection" if len(heading[1]) == 3 else "subsubsection"
            out.append(f"\\{level}*{{{_inline(heading[2])}}}")
        elif stripped:
            out.append(_inline(stripped))
        else:
            out.append("")
    flush()
    return out


def latex(
    title: str, sections: dict[str, str], found: Json, exhibits: Sequence[Json] = (),
    notes: Sequence[str] = (),
) -> str:  # fmt: skip
    """The paper as one LaTeX document that needs no other file."""
    head = [
        r"\documentclass[11pt]{article}",
        r"\usepackage[margin=2.5cm]{geometry}",
        r"\usepackage{fontspec}",
        r"\usepackage{parskip}",
        r"\usepackage{booktabs}",
        r"\usepackage{adjustbox}",
        r"\usepackage{tikz}",
        r"\setlength{\abovecaptionskip}{6pt}",
        r"\setlength{\belowcaptionskip}{6pt}",
        r"\title{" + _inline(title) + "}",
        r"\date{}",
        r"\begin{document}",
        r"\maketitle",
    ]
    body: list[str] = []
    # a long table would push the argument apart: it stands after it
    long = [x for x in exhibits if x["kind"] == "table" and len(x["rows"]) > LONG]
    waiting = {x["id"]: x for x in exhibits if x not in long}
    places = placed(sections, waiting.values())
    for name, text in sections.items():
        if name == "Abstract":
            body += [r"\begin{abstract}", *_body(text), r"\end{abstract}"]
            continue
        body.append(f"\\section{{{_inline(name)}}}")
        # an exhibit follows the paragraph that first speaks of it; a list stays whole
        for part in re.split(r"\n\s*\n(?!\s*(?:[-*]|\d+[.)])\s)", text):
            body += [*_body(part), ""]
            for called in called_in(part, places[name]):
                if called in waiting:
                    body += _exhibit(waiting.pop(called))
        if name == "Results":
            body += [line for x in waiting.values() for line in _exhibit(x)]
            waiting = {}
    body += [line for x in waiting.values() for line in _exhibit(x)]
    refs, methods = found.get("papers") or [], methods_cited(found)
    if methods and not refs:
        body += [r"\section*{References}", _inline(methods)]
    if refs:
        body += [r"\section*{References}", r"\begin{itemize}"]
        body += [
            f"\\item[{{{_inline('[' + p['id'] + ']')}}}] {_inline(_reference(p))}"
            + (f". doi:{_breaking(p['doi'])}" if p.get("doi") else "")
            for p in refs
        ]
        body += [r"\end{itemize}", *([_inline(methods)] if methods else [])]
    if long:
        body += [r"\clearpage", r"\section*{Appendix: detailed tables}"]
        body += [line for x in long for line in _exhibit(x, floats=False)]
    if notes:
        body += [r"\section*{Notes on this version}", *_body("\n".join(f"- {n}" for n in notes))]
    return "\n".join([*head, *body, r"\end{document}", ""])


#: the rows of a table and of a figure one page holds in letters that can be read
PAGE = {"table": 45, "figure": 25}


def _exhibit(x: Json, floats: bool = True) -> list[str]:
    """One float, or one for each page a long one takes; without ``floats`` it stays where it is
    said. It keeps the number the text calls it by."""
    kind, plot = x["kind"], x.get("plot")
    if plot is None:
        pages = _pages(x["rows"])
    elif "curves" in plot:
        pages = [_curve(plot)]
    else:
        marks, size = plot.get("marks") or [], PAGE["figure"]
        pages = [_figure(plot, marks[i : i + size]) for i in range(0, len(marks), size)] or [[]]
    out: list[str] = []
    for i, drawn in enumerate(pages):
        title = _inline(x["title"]) + (" (continued)" if i else "")
        title = re.sub(r"(?<!\.)$", ".", title)
        caption = [f"\\setcounter{{{kind}}}{{{int(x['id'].split()[-1]) - 1}}}",
                   f"\\caption{{{title}}}"]  # fmt: skip
        last = x["under"] if i == len(pages) - 1 else []
        under = [rf"\par\smallskip\begin{{minipage}}{{0.95\linewidth}}\footnotesize {_inline(u)}"
                 r"\end{minipage}" for u in last]  # fmt: skip
        held = [*([*drawn, *caption] if kind == "figure" else [*caption, *drawn]), *under]
        out += ([rf"\begin{{{kind}}}[htbp]", r"\centering", *held, rf"\end{{{kind}}}"]
                if floats else
                [r"\par\noindent\begin{minipage}{\linewidth}\centering",
                 rf"\makeatletter\def\@captype{{{kind}}}\makeatother", *held,
                 r"\end{minipage}\par\bigskip"])  # fmt: skip
    return out


#: the letters one line of a table holds before they would shrink too far to be read, and those of a
#: cell that is folded, and what a cell may hold before it is
LINE = 124
FOLDED, WHOLE = 30, 38


def _pages(rows: list[Json]) -> list[list[str]]:
    """The rows as tables of letters that can be read, on as many pages as they take: the sample
    stands above its rows, and what is too wide for one table goes on below. Rows that hold other
    columns than the first ones stand in a table of their own before a column is cut off."""
    pages: list[list[str]] = [[]]
    room = PAGE["table"]
    for columns, held, bands in _blocks(rows):
        cells = {c: [number(r[c]) for r in held] for c in columns}
        at = 0
        while at < len(held):
            if room < min(len(held) - at, 8) + 3:  # its head and a few rows go together
                pages.append([])
                room = PAGE["table"]
            room -= 3
            end = at
            while end < len(held) and room > 0:
                room -= max(1, *(math.ceil(len(cells[c][end]) / FOLDED) for c in columns))
                end += 1
            pages[-1] += [r"\par\medskip"] if pages[-1] else []
            pages[-1] += _tabular(columns, {c: v[at:end] for c, v in cells.items()},
                                  bands and bands[at:end])  # fmt: skip
            at = end
    return pages


def _blocks(rows: list[Json]) -> list[tuple[list[str], list[Json], list[str] | None]]:
    """The tables a wide one is told in: the columns, the rows, and the sample of each row."""
    columns = list(rows[0]) if rows else []
    if not columns:
        return []
    band = "sample" if columns[0] == "sample" and len(columns) > 1 else None

    def wide(c: str, held: list[Json]) -> int:
        longest = max(len(number(r[c])) for r in held)
        head = max(map(len, c.split()), default=0)
        return max(FOLDED if longest > WHOLE else longest, head) + 2

    def table(held: list[Json]) -> list[tuple[list[str], list[Json], list[str] | None]]:
        first, *others = [c for c in columns if c != band
                          and any(r[c] is not None for r in held)] or columns[:1]  # fmt: skip
        parts: list[list[str]] = [[]]
        for c in others:
            if parts[-1] and sum(wide(k, held) for k in (first, *parts[-1], c)) > LINE:
                parts.append([])
            parts[-1].append(c)
        return [([first, *p], held, [number(r[band]) for r in held] if band else None)
                for p in parts]  # fmt: skip

    if len(table(rows)) == 1:
        return table(rows)
    kinds: list[tuple[set[str], list[Json]]] = []
    for r in rows:
        filled = {c for c in columns[bool(band) + 1 :] if r[c] is not None}
        if kinds and 2 * len(filled & kinds[-1][0]) > min(len(filled), len(kinds[-1][0])):
            kinds[-1][0].update(filled)
            kinds[-1][1].append(r)
        else:
            kinds.append((filled, [r]))
    apart = kinds if len(kinds) <= 3 else [(set(), rows)]
    return [b for _, held in apart for b in table(held)]


def _head(c: str) -> str:
    """The name of a column on lines of its words, as even as they come."""
    lines: list[str] = []
    for w in c.split():
        if lines and len(lines[-1]) + len(w) < 14:
            lines[-1] += f" {w}"
        else:
            lines.append(w)
    folded = r"\\".join(_inline(x) for x in lines)
    return rf"\shortstack[l]{{{folded}}}" if len(lines) > 1 else folded


def _cell(said: str) -> str:
    return (
        _inline(said)
        if len(said) <= WHOLE
        else rf"\raggedright\let\\\tabularnewline {_inline(said)}"
    )


def _tabular(columns: list[str], cells: dict[str, list[str]], bands: list[str] | None) -> list[str]:
    form = "".join("p{4.5cm}" if any(len(x) > WHOLE for x in cells[c]) else "l" for c in columns)
    out = [r"\begin{adjustbox}{max width=\linewidth, max totalheight=0.8\textheight}",
           r"\footnotesize", rf"\begin{{tabular}}{{{form}}}", r"\toprule",
           " & ".join(_head(c) for c in columns) + r" \\", r"\midrule"]  # fmt: skip
    for i in range(len(cells[columns[0]])):
        if bands and (i == 0 or bands[i] != bands[i - 1]):
            said = bands[i][:1].upper() + bands[i][1:]
            out += [r"\addlinespace"] * (i > 0)
            out.append(rf"\multicolumn{{{len(columns)}}}{{l}}{{\emph{{{_inline(said)}}}}} \\")
        out.append(" & ".join(_cell(cells[c][i]) for c in columns) + r" \\")
    return [*out, r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}"]


WIDE, ROW = 9.0, 0.8  # centimetres: the axis, and the height of a row


def _figure(plot: Json, marks: list[Json]) -> list[str]:
    """The marks of one page on the axis of the whole figure, each on a row of its own beside its
    label."""
    every, lines = plot["marks"], plot["lines"]
    values = [v for m in every for v in (m.get("at"), m.get("low"), m.get("high"), m.get("bar"))
              if v is not None] + [x["at"] for x in lines]  # fmt: skip
    if any("bar" in m for m in every):
        values.append(0.0)
    axis = ticks(min(values), max(values))
    low, high = axis[0], axis[-1]

    def x(value: float) -> str:
        return f"{(value - low) / (high - low) * WIDE:.3f}"

    # a label that is folded needs the height of its lines
    row = max(ROW, *(0.42 * math.ceil(len(m["label"]) / 28) for m in marks))
    bottom = f"{-row * len(marks):.2f}"
    out = [r"\begin{adjustbox}{max width=\linewidth, max totalheight=0.8\textheight}",
           r"\begin{tikzpicture}[font=\footnotesize]"]  # fmt: skip
    for ref in lines:
        style = "gray" if ref["zero"] else "orange!80!black, dashed"
        out.append(rf"\draw[{style}] ({x(ref['at'])},0) -- ({x(ref['at'])},{bottom});")
    for i, m in enumerate(marks):
        y = f"{-row * (i + 0.5):.2f}"
        out.append(rf"\node[anchor=east, align=flush right, text width=5.4cm] at (-0.2,{y}) "
                   rf"{{{_inline(m['label'])}}};")  # fmt: skip
        if "bar" in m:
            out.append(rf"\draw[line width=8pt, blue!45!gray] ({x(0.0)},{y}) -- "
                       rf"({x(m['bar'])},{y});")  # fmt: skip
            out.append(
                rf"\node[anchor=west] at ({x(m['bar'])},{y}) "
                rf"{{{_inline(m.get('said') or number(m['bar']))}}};"
            )
            continue
        if m["low"] is not None and m["high"] is not None:
            out.append(rf"\draw[thick] ({x(m['low'])},{y}) -- ({x(m['high'])},{y});")
        out.append(rf"\fill ({x(m['at'])},{y}) circle (2pt);")
    out.append(rf"\draw (0,{bottom}) -- ({WIDE},{bottom});")
    out += [rf"\draw ({x(t)},{bottom}) -- ++(0,-0.1) node[below] {{{_inline(f'{t:.12g}')}}};"
            for t in axis]  # fmt: skip
    out.append(rf"\node[below] at ({WIDE / 2},{-row * len(marks) - 0.55:.2f}) "
               rf"{{{_inline(plot['axis'])}}};")  # fmt: skip
    return [*out, r"\end{tikzpicture}", r"\end{adjustbox}"]


#: one look for each curve, so that they are told apart without colour too
LOOKS = ("blue!70!black", "orange!85!black", "green!45!black", "red!70!black", "violet", "black")
HIGH = 6.0  # centimetres: the upright axis of a curve


def _curve(plot: Json) -> list[str]:
    """Curves on two axes, each named below in the look it is drawn in."""
    points = [p for c in plot["curves"] for p in c["points"] if p[1] is not None]
    ups = [y for _, y in points] + [x["at"] for x in plot["levels"]]
    across, up = (
        ticks(min(x for x, _ in points), max(x for x, _ in points)),
        ticks(min(ups), max(ups)),
    )
    if plot["diagonal"]:
        across = up = ticks(min(across[0], up[0]), max(across[-1], up[-1]))

    def at(x: float, y: float) -> str:
        return (f"({(x - across[0]) / (across[-1] - across[0]) * WIDE:.3f},"
                f"{(y - up[0]) / (up[-1] - up[0]) * HIGH:.3f})")  # fmt: skip

    out = [r"\begin{adjustbox}{max width=\linewidth, max totalheight=0.8\textheight}",
           r"\begin{tikzpicture}[font=\footnotesize]",
           rf"\draw (0,{HIGH}) -- (0,0) -- ({WIDE},0);"]  # fmt: skip
    out += [rf"\draw {at(t, up[0])} -- ++(0,-0.1) node[below] {{{_inline(f'{t:.12g}')}}};"
            for t in across]  # fmt: skip
    out += [rf"\draw {at(across[0], t)} -- ++(-0.1,0) node[left] {{{_inline(f'{t:.12g}')}}};"
            for t in up]  # fmt: skip
    if plot["diagonal"]:
        out.append(rf"\draw[gray] {at(across[0], up[0])} -- {at(across[-1], up[-1])};")
    for x in plot["levels"]:
        out.append(rf"\draw[gray, dashed] {at(across[0], x['at'])} -- {at(across[-1], x['at'])} "
                   rf"node[right] {{{_inline(x['label'])}}};")  # fmt: skip
    for i, c in enumerate(plot["curves"]):
        look = LOOKS[i % len(LOOKS)] + (", dashed" if c["dashed"] else "")
        path = "".join(
            ""
            if p[1] is None
            else (" -- " if i and c["points"][i - 1][1] is not None else " ") + at(*p)
            for i, p in enumerate(c["points"])
        ).strip()
        y = f"{-1.5 - 0.5 * i:.2f}"
        out += [rf"\draw[thick, {look}] {path};",
                *([] if c["dashed"] else [rf"\fill[{look}] {at(*p)} circle (1.2pt);"
                                          for p in c["points"] if p[1] is not None]),
                rf"\draw[thick, {look}] (0.2,{y}) -- (1.0,{y}) node[right, black] "
                rf"{{{_inline(c['label'])}}};"]  # fmt: skip
    out += [rf"\node[below] at ({WIDE / 2},-0.5) {{{_inline(plot['axis'])}}};",
            rf"\node[rotate=90] at (-1.4,{HIGH / 2}) {{{_inline(plot['up'])}}};"]  # fmt: skip
    return [*out, r"\end{tikzpicture}", r"\end{adjustbox}"]


def sections_of(md: str) -> dict[str, str]:
    """A paper in Markdown ("## Name" headings) back into its sections, in order."""
    found: dict[str, str] = {}
    name = None
    lines: list[str] = []
    for line in md.splitlines():
        m = re.match(r"^##\s+(.+?)\s*$", line)
        if m:
            if name is not None:
                found[name] = "\n".join(lines).strip()
            name, lines = m.group(1), []
        elif name is not None:
            lines.append(line)
    if name is not None:
        found[name] = "\n".join(lines).strip()
    return found
