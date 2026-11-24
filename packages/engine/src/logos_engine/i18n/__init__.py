"""How a question reads at the gate in the language the researcher reads.

Every question of every stage reaches the gate through ``RunContext.ask_async``, which shows it
through the run's ``Presenter``. The runner binds ``presenter_for(request.language)``: the words of
code in English, or a rewrite in the researcher's language whose numbers and options code checks
(``rewrite``), with the fixed words of the harness (``catalog``) when no rewrite passes.
"""

from __future__ import annotations

from logos_engine.context import AsWritten, Presenter

from .catalog import CATALOGS, Catalog, add_templates, add_words, bind_sentence
from .rewrite import Rewriting

__all__ = ["CATALOGS", "Catalog", "add_templates", "add_words", "bind_sentence", "presenter_for"]


def presenter_for(language: str) -> Presenter:
    """The presenter of a run read in ``language``."""
    catalog = CATALOGS.get(language)
    return AsWritten() if catalog is None else Rewriting(catalog)
