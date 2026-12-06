"""The rule an agent follows on the language of what the researcher reads.

A leaf module: the agent loop reads it. How a question reads at the gate is ``i18n``."""

from __future__ import annotations

from logos_contract.language import DEFAULT_LANGUAGE, NAMES

__all__ = ["language_rule"]

_RULE = """\
Language. The researcher reads {name}. Their problem, answers and \
notes may be in {name}: read them as they are.
- Write in natural {name} everything the researcher will read: the questions you ask and their \
options, proposals, the reasons and notes you give, summaries and the words of a finding.
- Address the researcher in a professional, neutral register: the plain second-person word of \
{name}, never a title, a role (student, learner) or a family or age-based word. Say what a thing \
means for their study. Never show the name of a tool, a field, a status or an internal id: say \
"it fits, with limits", not fit_with_limits.
- Name the role of a variable in the words of the researcher's own field, not of epidemiology: an \
"exposure" is the factor the study looks at, an "outcome" what it explains.
- Keep exact every number, the names of the columns as the data writes them, citations and the \
names of licences.
- Keep in English what the code reads back: an argument that is a name, a key, an id or a choice \
from a list, the search terms for the literature, and every field a later stage computes with.
- A manuscript is written in English, to the journal's standard."""


def language_rule(language: str) -> str | None:
    """The rule to add to an agent's system prompt in ``language``; None for the default."""
    if language == DEFAULT_LANGUAGE or language not in NAMES:
        return None
    return _RULE.format(name=NAMES[language])
