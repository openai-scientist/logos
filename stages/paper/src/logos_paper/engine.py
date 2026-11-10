"""The paper engine: turn an evidence bundle into a paper a team can edit and submit, on the
common stage harness. Read this file to know the whole flow.

    inputs and provenance -> facts, claims, limitations -> references (doi.org) -> figures ->
    the Scribe writes the sections -> review -> paper pack, Markdown, PDF, sources, facts

Code runs the prelude (``prelude.py``): it reads the bundle, the plan, the lock, the snapshot and
the literature base, refuses a set that is not one study, and builds the facts table (every
number the paper may print, with the record it comes from), the claims with their verdicts, the
limitations, the references whose DOI resolves, and the figures of the plan's slots. Code also
writes the methods, the results tables and verdict statements, the declarations, the
reproducibility record, the supplement and the STROBE and RECORD checklist (``assemble.py``).

One agent, the Scribe, writes the words of the title, abstract, introduction, results narrative,
discussion and conclusion with the tools of ``tools.py``. It never types a number: it writes
tokens that code renders, and a text that states a result more strongly than its verdict allows
is refused (``sections.py``, ``lexicon.py``). Every contract item is a check on the workspace
(``items.py``). After the work, four reviewers read the paper and the Scribe repairs what they
confirm (``reviewers.py``). ``handoff.py`` builds the published files.
"""

from __future__ import annotations

from importlib import metadata

from logos_engine import EngineSpec
from logos_engine.harness import HarnessSpec, to_engine_spec

from logos_paper import handoff, names
from logos_paper.items import CONTRACT
from logos_paper.literature import Resolver, doi_metadata
from logos_paper.prelude import (
    prelude_facts,
    prelude_figures,
    prelude_formats,
    prelude_inputs,
    prelude_references,
)
from logos_paper.prompt import SYSTEM_PROMPT
from logos_paper.reviewers import REVIEWERS, fix
from logos_paper.settings import PaperSettings
from logos_paper.tools import ACTIONS, scribe_tools

ENGINE_KEY = names.ENGINE_KEY
#: Turns of one repair task: a brief and a write for each of the nine sections, and retries.
REPAIR_TURNS = 40


def _version() -> str:
    try:
        return metadata.version("logos-paper")
    except metadata.PackageNotFoundError:
        return "0+unknown"


def build_spec(resolve: Resolver = doi_metadata) -> EngineSpec:
    """``resolve`` looks a DOI up; tests pass one that never reaches the network."""
    harness = HarnessSpec(
        engine_key=ENGINE_KEY,
        version=_version(),
        contract=CONTRACT,
        prelude=[
            prelude_inputs,
            prelude_facts,
            prelude_references(resolve),
            prelude_figures,
            prelude_formats,
        ],
        tools=scribe_tools(),
        actions=ACTIONS,
        guards=[],
        reviewers=REVIEWERS,
        system_prompt=SYSTEM_PROMPT,
        handoff=(names.PACK_FILE, names.PACK),
        build_handoff=handoff.build_pack,
        input_schemas=[names.BUNDLE, names.PLAN, names.LOCK, names.SNAPSHOT, names.LITERATURE],
        settings_model=PaperSettings,
        repair_turns=REPAIR_TURNS,
        review_object="manuscript",
        fix=fix,
        outputs=[
            (names.MARKDOWN_FILE, names.MARKDOWN, handoff.build_markdown),
            (names.PDF_FILE, names.PDF, handoff.build_pdf),
            (names.SOURCES_FILE, names.SOURCES, handoff.build_sources),
            (names.FACTS_FILE, names.FACTS, handoff.build_facts),
        ],
    )
    return to_engine_spec(harness)
