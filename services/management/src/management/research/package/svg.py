"""The drawing parts of the figures: plain functions that return SVG text. No plotting library,
no network. Colours are tokens that switch with the reader's light or dark setting; meaning never
rests on colour alone (a shape, a label or a line style carries it too)."""

from __future__ import annotations

import math
import textwrap
from collections.abc import Callable, Sequence
from html import escape
from typing import Any

WIDTH = 480
LEFT = 24
RIGHT = WIDTH - 24
ROW = 58

_STYLE = (
    ".lg{--bg:#ffffff;--ink:#1b1f24;--mute:#505a66;--rule:#8a94a0;--band:#d6e6f7;"
    "--mark:#0b5cad;--box:#f1f4f8}"
    "@media (prefers-color-scheme:dark){.lg{--bg:#14181d;--ink:#e8ebef;--mute:#aab3be;"
    "--rule:#6b7683;--band:#223a55;--mark:#7db7f5;--box:#1d232a}}"
    ".lg text{fill:var(--ink);font:14px system-ui,-apple-system,Segoe UI,sans-serif}"
    ".lg .m{fill:var(--mute);font-size:13px}.lg .b{font-weight:700}"
    ".lg .bg{fill:var(--bg)}.lg .band{fill:var(--band)}.lg .box{fill:var(--box);"
    "stroke:var(--rule);stroke-width:1}"
    ".lg .ln{stroke:var(--rule);stroke-width:1;fill:none}"
    ".lg .nul{stroke:var(--ink);stroke-width:1.2;stroke-dasharray:4 3;fill:none}"
    ".lg .iv{stroke:var(--mark);stroke-width:2;fill:none}"
    ".lg .pt{fill:var(--mark);stroke:var(--mark);stroke-width:1.5}"
    ".lg .hol{fill:var(--bg);stroke:var(--mark);stroke-width:2}"
    ".lg .bar{fill:var(--mark)}"
)


def esc(value: Any) -> str:
    return escape(str(value), quote=True)


def n1(value: float) -> str:
    return f"{value:.1f}"


def clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def wrap(text: str, width: int) -> list[str]:
    return textwrap.wrap(text, width=width, break_long_words=True) or [""]


def say(value: Any) -> str:
    """A number as the figure prints it."""
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def frame(height: float, body: str, title: str, desc: str) -> str:
    """A whole SVG document: a background, a title and a description for assistive technology,
    and the body. It carries its own style, so the file also reads on its own."""
    return (
        f'<svg class="lg" xmlns="http://www.w3.org/2000/svg" '
        f'viewBox="0 0 {WIDTH} {math.ceil(height)}" '
        f'width="100%" role="img" aria-label="{esc(title)}">'
        f"<style>{_STYLE}</style><title>{esc(title)}</title><desc>{esc(desc)}</desc>"
        f'<rect class="bg" x="0" y="0" width="{WIDTH}" height="{math.ceil(height)}"/>{body}</svg>'
    )


def text(x: float, y: float, content: str, *, css: str = "", anchor: str = "start") -> str:
    cls = f' class="{css}"' if css else ""
    return f'<text x="{n1(x)}" y="{n1(y)}"{cls} text-anchor="{anchor}">{esc(content)}</text>'


def line(x1: float, y1: float, x2: float, y2: float, css: str = "ln") -> str:
    return f'<line class="{css}" x1="{n1(x1)}" y1="{n1(y1)}" x2="{n1(x2)}" y2="{n1(y2)}"/>'


def ticks(low: float, high: float, target: int = 5) -> list[float]:
    """Round tick positions that cover the range."""
    span = high - low
    if span <= 0:
        return [low]
    raw = span / target
    magnitude = 10 ** math.floor(math.log10(raw))
    step = next(m * magnitude for m in (1, 2, 5, 10) if m * magnitude >= raw)
    first = math.ceil(low / step - 1e-9) * step
    found, t = [], first
    while t <= high + step * 1e-9:
        found.append(round(t, 10))
        t += step
    return found


def padded(low: float, high: float) -> tuple[float, float]:
    span = (high - low) or abs(high) or 1.0
    return low - span * 0.04, high + span * 0.04


def scale(low: float, high: float) -> Callable[[float], float]:
    width = (high - low) or 1.0
    return lambda v: LEFT + (v - low) / width * (RIGHT - LEFT)


def axis(
    x_of: Callable[[float], float], low: float, high: float, y: float, label: str
) -> tuple[str, float]:
    """A horizontal axis with round ticks and a label; returns the SVG and its bottom edge."""
    parts = [line(LEFT, y, RIGHT, y)]
    for t in ticks(low, high):
        x = x_of(t)
        parts.append(line(x, y, x, y + 5))
        parts.append(text(x, y + 19, f"{t:g}", css="m", anchor="middle"))
    lines = wrap(label, 70)
    for i, part in enumerate(lines):
        parts.append(text(LEFT, y + 38 + 15 * i, part, css="m"))
    return "".join(parts), y + 38 + 15 * len(lines)


def mark(x: float, y: float, planned: bool) -> str:
    """The point of an estimate: a filled diamond for the planned row, a hollow circle for the
    others."""
    if planned:
        points = f"{n1(x)},{n1(y - 7)} {n1(x + 7)},{n1(y)} {n1(x)},{n1(y + 7)} {n1(x - 7)},{n1(y)}"
        return f'<polygon class="pt" points="{points}"/>'
    return f'<circle class="hol" cx="{n1(x)}" cy="{n1(y)}" r="4.5"/>'


def interval_rows(
    rows: Sequence[dict[str, Any]],
    x_of: Callable[[float], float],
    top: float,
    band: tuple[float, float] | None = None,
) -> tuple[str, float]:
    """One block per row: a label, the numbers in words, and the point with its interval on the
    shared axis, over a stripe that shows the margin band and a dashed line at zero. A row with
    no value says so. Returns the SVG and the bottom edge of the block."""
    parts: list[str] = []
    for i, row in enumerate(rows):
        y = top + i * ROW
        planned = bool(row.get("planned"))
        cy = y + 45
        if band is not None:
            parts.append(
                f'<rect class="band" x="{n1(x_of(band[0]))}" y="{n1(cy - 11)}" '
                f'width="{n1(x_of(band[1]) - x_of(band[0]))}" height="22"/>'
            )
        parts.append(line(x_of(0), cy - 11, x_of(0), cy + 11, "nul"))
        parts.append(text(LEFT, y + 14, clip(str(row["label"]), 52), css="b" if planned else ""))
        value, low, high = row.get("value"), row.get("low"), row.get("high")
        if value is None:
            parts.append(text(LEFT, y + 30, "not computed", css="m"))
            continue
        said = say(value)
        if low is not None and high is not None:
            said += f"  [{say(low)}, {say(high)}]"
        else:
            said += "  (no interval)"
        if row.get("detail"):
            said += f"  {row['detail']}"
        parts.append(text(LEFT, y + 30, clip(said, 62), css="m"))
        if low is not None and high is not None:
            parts.append(line(x_of(low), cy, x_of(high), cy, "iv"))
            for end in (low, high):
                parts.append(line(x_of(end), cy - 5, x_of(end), cy + 5, "iv"))
        parts.append(mark(x_of(value), cy, planned))
    return "".join(parts), top + len(rows) * ROW


def legend(entries: Sequence[tuple[str, str]], y: float) -> tuple[str, float]:
    """A swatch and a sentence per line; the swatch is a band or a dashed line."""
    parts = []
    for i, (kind, words) in enumerate(entries):
        yy = y + i * 18
        if kind == "band":
            parts.append(
                f'<rect class="band" x="{LEFT}" y="{n1(yy - 10)}" width="22" height="12"/>'
            )
        elif kind == "null":
            parts.append(line(LEFT, yy - 4, LEFT + 22, yy - 4, "nul"))
        elif kind == "planned":
            parts.append(mark(LEFT + 11, yy - 4, True))
        else:
            parts.append(mark(LEFT + 11, yy - 4, False))
        parts.append(text(LEFT + 32, yy, words, css="m"))
    return "".join(parts), y + len(entries) * 18


def box(
    x: float, y: float, w: float, lines: Sequence[str], *, strong: bool = False
) -> tuple[str, float]:
    """A framed box of wrapped text; returns the SVG and its height."""
    chars = max(8, int((w - 16) / 6.6))
    shown = [part for raw in lines for part in wrap(raw, chars)]
    h = 12 + 16 * len(shown)
    parts = [f'<rect class="box" x="{n1(x)}" y="{n1(y)}" width="{n1(w)}" height="{n1(h)}" rx="4"/>']
    for i, part in enumerate(shown):
        parts.append(text(x + 8, y + 18 + 16 * i, part, css="b" if strong and i == 0 else ""))
    return "".join(parts), h


def arrow(x1: float, y1: float, x2: float, y2: float) -> str:
    """A line with a head at its end; the heads used here all point right or down."""
    head = (
        f"{n1(x2)},{n1(y2)} {n1(x2 - 7)},{n1(y2 - 4)} {n1(x2 - 7)},{n1(y2 + 4)}"
        if y1 == y2
        else f"{n1(x2)},{n1(y2)} {n1(x2 - 4)},{n1(y2 - 7)} {n1(x2 + 4)},{n1(y2 - 7)}"
    )
    return line(x1, y1, x2, y2) + f'<polygon class="pt" points="{head}"/>'
