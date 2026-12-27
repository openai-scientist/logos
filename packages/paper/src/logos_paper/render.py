"""The paper as Markdown and as LaTeX for tectonic: sections, figures from the package, the
references the literature review kept. Pure: the service compiles the LaTeX."""

from __future__ import annotations

import re
from typing import Any

Json = dict[str, Any]


def markdown(title: str, sections: dict[str, str], found: Json) -> str:
    out = [f"# {title}", ""]
    for name, body in sections.items():
        out += [f"## {name}", "", body.strip(), ""]
    out += ["## References", ""]
    out += [f"- [{p['id']}] {p.get('title') or 'Untitled'}" + (f". doi:{p['doi']}" if p.get("doi")
            else "") for p in found.get("papers") or []] or ["None cited."]  # fmt: skip
    return "\n".join(out).rstrip() + "\n"


_SPECIAL = {"&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{",
            "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
            "\\": r"\textbackslash{}"}  # fmt: skip


def _escape(text: str) -> str:
    return "".join(_SPECIAL.get(c, c) for c in text)


def _inline(text: str) -> str:
    text = _escape(text)
    text = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", text)
    text = re.sub(r"(?<!\*)\*(?!\*)(.+?)\*(?!\*)", r"\\emph{\1}", text)
    text = text.replace("±", r"$\pm$").replace("×", r"$\times$").replace("≤", r"$\le$")
    return text.replace("≥", r"$\ge$").replace("−", "-")


def _body(md: str) -> list[str]:
    out: list[str] = []
    items: list[str] = []

    def flush() -> None:
        if items:
            out.extend(["\\begin{itemize}", *[f"\\item {i}" for i in items], "\\end{itemize}"])
            items.clear()

    for line in md.splitlines():
        stripped = line.strip()
        if stripped.startswith(("- ", "* ")):
            items.append(_inline(stripped[2:]))
            continue
        flush()
        if stripped.startswith("### "):
            out.append(f"\\subsection*{{{_inline(stripped[4:])}}}")
        elif stripped:
            out.append(_inline(stripped))
        else:
            out.append("")
    flush()
    return out


def latex(title: str, sections: dict[str, str], found: Json, figures: list[Json]) -> str:
    """The paper as a LaTeX document; ``figures`` each with its ``id``, ``file`` (as written
    beside the .tex) and ``title``."""
    head = [
        r"\documentclass[11pt]{article}",
        r"\usepackage[margin=2.5cm]{geometry}",
        r"\usepackage{graphicx}",
        r"\usepackage{fontspec}",
        r"\usepackage{parskip}",
        r"\title{" + _inline(title) + "}",
        r"\date{}",
        r"\begin{document}",
        r"\maketitle",
    ]
    body: list[str] = []
    for name, text in sections.items():
        if name == "Abstract":
            body += [r"\begin{abstract}", *_body(text), r"\end{abstract}"]
            continue
        body += [f"\\section{{{_inline(name)}}}", *_body(text)]
        if name == "Results":
            for f in figures:
                body += [
                    r"\begin{figure}[ht]",
                    r"\centering",
                    f"\\includegraphics[width=0.9\\linewidth]{{{f['file']}}}",
                    f"\\caption{{{_inline(f.get('title') or '')} ({_inline(f['id'])})}}",
                    r"\end{figure}",
                ]
    refs = found.get("papers") or []
    if refs:
        body += [r"\section*{References}", r"\begin{itemize}"]
        body += [
            f"\\item[{_inline('[' + p['id'] + ']')}] {_inline(p.get('title') or 'Untitled')}"
            + (f". doi:{_inline(p['doi'])}" if p.get("doi") else "")
            for p in refs
        ]
        body.append(r"\end{itemize}")
    return "\n".join([*head, *body, r"\end{document}", ""])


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
