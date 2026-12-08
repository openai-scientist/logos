"""The literature search moved to the question core (``logos_question.literature``).

This name stays for the code of the stage that still imports it: every module below it is the
question core's own module object, not a copy, so a patch of one is a patch of the other."""

import importlib
import sys

from logos_question import literature as _core
from logos_question.literature import *  # noqa: F403

__all__ = _core.__all__

_MODULES = (
    "dedup",
    "models",
    "search",
    "providers",
    "providers.arxiv",
    "providers.crossref",
    "providers.http",
    "providers.openalex",
    "providers.semantic_scholar",
)
for _name in _MODULES:
    sys.modules[f"{__name__}.{_name}"] = importlib.import_module(f"{_core.__name__}.{_name}")
