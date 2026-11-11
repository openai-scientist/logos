"""The frame of every question the stage puts to the researcher: a short topic label, 2 to 4
options each with a line on what picking it does, and the option code recommends first and marked.
The options and their meaning come from code; ``frame_problems`` lists what a question lacks."""

from __future__ import annotations

from collections.abc import Sequence

from logos_engine.context import OTHER_OPTION, AskOption

HEADER_MAX = 12  # characters of the topic label
RECOMMENDED_MARK = " (recommended)"
_OPTIONS = range(2, 5)  # the options the researcher sees, with the one that takes a typed answer


def recommended_first(options: Sequence[AskOption], recommended: str) -> list[AskOption]:
    """``options`` with the recommended one first and marked as recommended."""
    chosen = next(o for o in options if o.id == recommended)
    marked = chosen.model_copy(update={"label": f"{chosen.label}{RECOMMENDED_MARK}"})
    return [marked, *(o for o in options if o.id != recommended)]


def frame_problems(header: str, question: str, options: Sequence[AskOption]) -> list[str]:
    """What breaks the frame: a missing or long topic label, a count of options outside 2 to 4
    (with the typed answer), an option with no description, a recommended mark anywhere but first,
    an ellipsis."""
    shown = [*options, OTHER_OPTION]
    problems = []
    if not header.strip() or len(header) > HEADER_MAX:
        problems.append(f"the topic label is empty or longer than {HEADER_MAX} characters")
    if len(shown) not in _OPTIONS:
        problems.append("a question has 2 to 4 options")
    problems += [f"option {o.id} has no description" for o in shown if not o.description.strip()]
    marked = [i for i, o in enumerate(shown) if o.label.endswith(RECOMMENDED_MARK)]
    if marked != [0]:
        problems.append("the recommended option is first and the only one marked")
    if "…" in question or any("…" in o.label or "…" in o.description for o in shown):
        problems.append("a question and its options hold no ellipsis")
    return problems
