"""What the researcher has on screen when they ask an agent of a Workspace, and how the agent
reads it.

A question goes with the stage and the part of the page the researcher looks at, what they asked
about from the page, what they changed and did not save, and what waits for them; the platform
adds what it knows of the Workspace now. "This" and "here" in a question then mean something to
the agent. The question they typed is the first line of the turn's text, so the conversation
reads back from the Study Record as they wrote it; the screen follows after ``SCREEN``."""

from __future__ import annotations

from pydantic import BaseModel, Field

#: Where the researcher's own words end in a turn's text.
SCREEN = "\n\n<screen>"
READ_AS_CONTEXT = (
    "Read this as context: 'this', 'here' and 'it' in the question point at it. Answer the "
    "question; do not repeat this block."
)


class Focus(BaseModel):
    """What the researcher asked about from the page (a figure, a finding, a question card, a
    critique item, an agent's proposal)."""

    kind: str = Field(min_length=1, max_length=40)
    label: str = Field(min_length=1, max_length=200)
    text: str = Field(default="", max_length=2000)


class Unsaved(BaseModel):
    field: str = Field(min_length=1, max_length=80)
    saved: str = Field(default="", max_length=300)
    draft: str = Field(default="", max_length=300)


class Screen(BaseModel):
    """What the researcher has on screen when they ask; every part is short and optional."""

    stage: str = Field(min_length=1, max_length=40)
    stage_label: str = Field(default="", max_length=120)
    #: the id of the object open on the page (a plan of a design Workspace)
    object_id: str | None = Field(default=None, max_length=64)
    step: str | None = Field(default=None, max_length=10)
    tab: str | None = Field(default=None, max_length=60)
    in_view: list[str] = Field(default_factory=list, max_length=12)
    shown: list[str] = Field(default_factory=list, max_length=16)
    focus: Focus | None = None
    unsaved: list[Unsaved] = Field(default_factory=list, max_length=20)
    waiting: list[str] = Field(default_factory=list, max_length=8)
    editable: bool = True


class Ask(BaseModel):
    text: str = Field(min_length=1, max_length=8000)
    screen: Screen | None = None


def short(text: str, n: int = 200) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[: n - 1] + "…"


def researcher_lines(screen: Screen | None) -> list[str]:
    """What the researcher sees, as the agent reads it."""
    if screen is None:
        return []
    lines: list[str] = []
    where = f'stage "{screen.stage_label or screen.stage}"'
    if screen.step:
        where += f" (step {screen.step})"
    if screen.tab:
        where += f', tab "{screen.tab}"'
    lines.append(f"The researcher is on {where}.")
    if screen.in_view:
        lines.append("On their screen now: " + "; ".join(short(x, 120) for x in screen.in_view))
    if screen.shown:
        lines.append("The figures it shows: " + "; ".join(short(x, 160) for x in screen.shown))
    if screen.focus is not None:
        f = screen.focus
        about = f"They asked from the page about {f.kind} “{short(f.label)}”"
        lines.append(about + (f": {short(f.text, 1200)}" if f.text else "."))
    if screen.unsaved:
        changed = [
            f"{u.field}: saved {short(u.saved, 80) or '(empty)'} → in their form "
            f"{short(u.draft, 80) or '(empty)'}"
            for u in screen.unsaved
        ]
        lines.append("Changed in their form, not saved yet: " + "; ".join(changed))
    if screen.waiting:
        lines.append("Waiting for them: " + "; ".join(short(x, 160) for x in screen.waiting))
    if not screen.editable:
        lines.append("They may read this only; they cannot change it.")
    return lines


def block(lines: list[str]) -> str:
    """The lines as the ``<screen>`` block that follows the researcher's words."""
    return SCREEN + "\n" + "\n".join(lines) + "\n</screen>"
