"""Which explicit researcher answer is behind the code that runs now.

A write in the researcher's name (a decision ``by="researcher"``, a ``Workspace.put`` as
``Actor.user``) is refused unless an answer of the researcher is running: the one that approved
the action, picked an option or typed the words. ``under_answer`` opens that scope with the id of
the answer; the write path reads it (``current_answer_ref``) and records it as the answer the
record rests on."""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

#: The id of the researcher answer that lets the running code go on; empty when none did.
current_answer_ref: ContextVar[str] = ContextVar("answer_ref", default="")


class ResearcherAnswerRequired(ValueError):
    """A write in the researcher's name made outside any explicit researcher answer."""


@contextmanager
def under_answer(ref: str) -> Iterator[None]:
    """Run code on behalf of the researcher answer ``ref``; an empty ``ref`` changes nothing
    (no researcher answered, so the scope stays as it was)."""
    if not ref:
        yield
        return
    token = current_answer_ref.set(ref)
    try:
        yield
    finally:
        current_answer_ref.reset(token)
