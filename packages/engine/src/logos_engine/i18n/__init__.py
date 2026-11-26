"""How a question reads at the gate in the language the researcher reads.

Every question of every stage reaches the gate through ``RunContext.ask_async``, which shows it
through the run's ``Presenter``. The runner binds ``presenter_for(request.language, rewrite)``. A
stage writes its gates in the run's language itself: the agent's own words, and static text keyed
by id in that language. The words of the harness that stay the same in every run (option labels,
the labels of a frame) are put into the language by the catalog, with no model call. Only an
engine that asks for it (``EngineSpec.rewrites_gates``, and the ``REWRITING_ENGINES`` below) has
its questions rewritten by a model (``rewrite``).
"""

from __future__ import annotations

from typing import Any

from logos_engine.context import AskOption, AsWritten, Presenter, Shown

from .catalog import CATALOGS, Catalog, add_templates, add_words, bind_sentence
from .rewrite import Rewriting

__all__ = [
    "CATALOGS",
    "REWRITING_ENGINES",
    "Catalog",
    "Labelled",
    "add_templates",
    "add_words",
    "bind_sentence",
    "presenter_for",
]


#: The engines whose questions a model rewrites into the run's language, whatever their spec says.
REWRITING_ENGINES = frozenset({"writing"})


class Labelled(AsWritten):
    """A question as the stage wrote it, in the run's language; only the fixed words of the
    harness (option labels, the labels of a frame) are put into that language, from the catalog."""

    def __init__(self, catalog: Catalog) -> None:
        self.catalog = catalog

    def gate(self, prompt: str) -> str:
        return self.catalog.text(prompt)

    async def present(
        self, ctx: Any, question: str, options: list[AskOption], why: str, header: str
    ) -> Shown:
        return self.catalog.shown(question, options, why, header)


def presenter_for(language: str, rewrite: bool = False) -> Presenter:
    """The presenter of a run read in ``language``: a model rewrites its questions only when
    ``rewrite`` says so."""
    catalog = CATALOGS.get(language)
    if catalog is None:
        return AsWritten()
    return Rewriting(catalog) if rewrite else Labelled(catalog)
