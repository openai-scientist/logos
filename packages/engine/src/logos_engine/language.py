"""The rule an agent follows on the language of what the researcher reads (see ``vietnamese``).

A leaf module: the agent loop reads it, and so does every module above it."""

from __future__ import annotations

__all__ = ["LANGUAGE_RULE", "language_rule"]

#: Added to the system prompt of every agent when the researcher reads Vietnamese.
LANGUAGE_RULE = """\
Language. The researcher is a Vietnamese university student. Their problem, answers and notes may \
be in Vietnamese: read them as they are.
- Write in natural Vietnamese everything the researcher will read: the questions you ask and their \
options, proposals, the reasons and notes you give, summaries and the words of a finding.
- Speak from the student's side. Say what a thing means for their study. Never show the name of a \
tool, a field, a status or an internal id: write "phù hợp nhưng còn giới hạn", not \
fit_with_limits.
- Keep exact every number, the names of the columns as the data writes them, citations and the \
names of licences.
- Keep in English what the code reads back: an argument that is a name, a key, an id or a choice \
from a list, the search terms for the literature, and every field a later stage computes with.
- A manuscript is written in English, to the journal's standard."""


def language_rule(language: str) -> str | None:
    """The rule to add to an agent's system prompt in ``language``; None for English."""
    return LANGUAGE_RULE if language == "vi" else None
