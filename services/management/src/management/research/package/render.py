"""A report as blocks, and the two ways to write it: Markdown with the figures as files, and one
self-contained HTML page with the figures inline. No script, no external request."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from html import escape
from typing import Any

from management.research.package.figures import Draft


@dataclass(frozen=True)
class Placed:
    """A figure on its place in the report: its number and the file it is saved under."""

    number: int
    draft: Draft
    path: str

    @property
    def label(self) -> str:
        return f"Figure {self.number}. {self.draft.title}."

    @property
    def note(self) -> str:
        return f"{self.draft.caption} Drawn from: {', '.join(self.draft.sources)}."


@dataclass
class Report:
    blocks: list[tuple[Any, ...]] = field(default_factory=list)
    figures: list[Placed] = field(default_factory=list)

    def add(self, *block: Any) -> None:
        self.blocks.append(block)


def _cell(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def _md_table(header: Sequence[str], rows: Sequence[Sequence[Any]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    return lines + ["| " + " | ".join(_cell(c) for c in row) + " |" for row in rows] + [""]


def to_markdown(report: Report, title: str) -> str:
    lines = [f"# {title}", ""]
    for kind, *rest in report.blocks:
        if kind == "h":
            level, words = rest[0], rest[1]
            lines += ["#" * level + " " + words, ""]
        elif kind == "p":
            lines += [rest[0], ""]
        elif kind == "model":
            lines += [f"> {rest[0]}", ""]
        elif kind == "ul":
            lines += [f"- {item}" for item in rest[0]] + [""]
        elif kind == "reading":
            lines += ["> *Written by the model, not computed.*", ">"]
            for label, words in rest[0]:
                if isinstance(words, list):
                    lines += [f"> **{label}.**", ">"] + [f"> - {item}" for item in words] + [">"]
                else:
                    lines += [f"> **{label}.** {words}", ">"]
            lines += [""]
        elif kind == "cover":
            for label, words in rest[0]:
                if isinstance(words, list):
                    lines += [f"**{label}.**", ""] + [f"- {item}" for item in words] + [""]
                else:
                    lines += [f"**{label}.** {words}", ""]
        elif kind == "table":
            if rest[2]:
                lines += [f"*{rest[2]}*", ""]
            lines += _md_table(rest[0], rest[1])
        elif kind == "figure":
            placed: Placed = rest[0]
            lines += [
                f"![{placed.label}]({placed.path})",
                "",
                f"**{placed.label}** {placed.note}",
                "",
            ]
        elif kind == "refs":
            for i, ref in enumerate(rest[0], start=1):
                link = f" [{ref['label']}]({ref['link']})" if ref["link"] else ""
                lines.append(f"{i}. {ref['text']}{link}")
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


_CSS = """
:root{--bg:#fbfbfa;--ink:#1b1f24;--mute:#505a66;--rule:#c9d0d8;--card:#f1f4f8;
--link:#0b5cad;--model:#7a4a00}
@media (prefers-color-scheme:dark){:root{--bg:#14181d;--ink:#e8ebef;--mute:#aab3be;
--rule:#3b444e;--card:#1d232a;--link:#7db7f5;--model:#f0c27a}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);
font:16px/1.55 system-ui,-apple-system,Segoe UI,sans-serif}
main{max-width:46rem;margin:0 auto;padding:1.25rem 16px 4rem}
h1{font-size:1.6rem;line-height:1.25;margin:.5rem 0 1rem}
h2{font-size:1.25rem;margin:2.4rem 0 .6rem;padding-top:.8rem;border-top:1px solid var(--rule)}
h3{font-size:1.05rem;margin:1.6rem 0 .4rem}
p,li{overflow-wrap:anywhere}
a{color:var(--link)}
.cover{background:var(--card);border:1px solid var(--rule);border-radius:8px;
padding:.9rem 1rem;margin:1rem 0}
.cover p{margin:.5rem 0}
.cover .label,.model .label{font-weight:700}
.model{border-left:4px solid var(--model);margin:1rem 0;padding:.1rem 1rem;color:var(--ink)}
.model::before{content:"Written by the model, not computed";display:block;
font-size:.8rem;font-weight:700;color:var(--model)}
.scroll{overflow-x:auto;margin:.6rem 0 1.2rem}
table{border-collapse:collapse;width:100%;font-size:.88rem}
th,td{border:1px solid var(--rule);padding:.35rem .5rem;text-align:left;
vertical-align:top;overflow-wrap:anywhere}
th{background:var(--card)}
.caption{font-size:.85rem;color:var(--mute);margin:.8rem 0 .2rem}
figure{margin:1.2rem 0}
figure svg{display:block;width:100%;height:auto;border:1px solid var(--rule);border-radius:6px}
figcaption{font-size:.88rem;color:var(--mute);margin-top:.4rem}
ol.refs{padding-left:1.4rem;font-size:.9rem}
@media print{body{background:#fff;color:#000}}
"""


def _html_table(header: Sequence[str], rows: Sequence[Sequence[Any]], caption: str | None) -> str:
    head = "".join(f"<th>{escape(str(h))}</th>" for h in header)
    body = "".join(
        "<tr>" + "".join(f"<td>{escape(str(c))}</td>" for c in row) + "</tr>" for row in rows
    )
    cap = f'<p class="caption">{escape(caption)}</p>' if caption else ""
    table = f"<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"
    return f'{cap}<div class="scroll">{table}</div>'


def to_html(report: Report, title: str) -> str:
    out = [f"<h1>{escape(title)}</h1>"]
    for kind, *rest in report.blocks:
        if kind == "h":
            level, words = rest[0], rest[1]
            out.append(f"<h{level}>{escape(words)}</h{level}>")
        elif kind == "p":
            out.append(f"<p>{escape(rest[0])}</p>")
        elif kind == "model":
            out.append(f'<div class="model"><p>{escape(rest[0])}</p></div>')
        elif kind == "ul":
            out.append("<ul>" + "".join(f"<li>{escape(i)}</li>" for i in rest[0]) + "</ul>")
        elif kind == "reading":
            parts = []
            for label, words in rest[0]:
                if isinstance(words, list):
                    parts.append(
                        f'<p><span class="label">{escape(label)}.</span></p><ul>'
                        + "".join(f"<li>{escape(item)}</li>" for item in words)
                        + "</ul>"
                    )
                else:
                    parts.append(
                        f'<p><span class="label">{escape(label)}.</span> {escape(words)}</p>'
                    )
            out.append('<div class="model">' + "".join(parts) + "</div>")
        elif kind == "cover":
            parts = []
            for label, words in rest[0]:
                if isinstance(words, list):
                    parts.append(
                        f'<p><span class="label">{escape(label)}.</span></p><ul>'
                        + "".join(f"<li>{escape(item)}</li>" for item in words)
                        + "</ul>"
                    )
                else:
                    parts.append(
                        f'<p><span class="label">{escape(label)}.</span> {escape(words)}</p>'
                    )
            out.append('<section class="cover">' + "".join(parts) + "</section>")
        elif kind == "table":
            out.append(_html_table(rest[0], rest[1], rest[2]))
        elif kind == "figure":
            placed: Placed = rest[0]
            caption = f"<strong>{escape(placed.label)}</strong> {escape(placed.note)}"
            out.append(
                f'<figure id="figure-{placed.number}">{placed.draft.svg}'
                f"<figcaption>{caption}</figcaption></figure>"
            )
        elif kind == "refs":
            items = []
            for ref in rest[0]:
                href, label = escape(ref["link"], quote=True), escape(ref["label"])
                link = f' <a href="{href}" rel="noopener">{label}</a>' if ref["link"] else ""
                items.append(f"<li>{escape(ref['text'])}{link}</li>")
            out.append('<ol class="refs">' + "".join(items) + "</ol>")
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{escape(title)}</title><style>{_CSS}</style></head><body><main>"
        + "".join(out)
        + "</main></body></html>\n"
    )
