"""Wire names of the engine, in one place. The engine key is also the Platform's stage key."""

from logos_contract.handoff import (
    HANDOFF_SCHEMAS,
    AnalysisPlan,
    DatasetSnapshot,
    EvidenceBundle,
    LiteratureBase,
    Lock,
    PaperPack,
)

ENGINE_KEY = "paper"

#: The inputs of a run: five hand-off objects of the stages before this one.
BUNDLE = HANDOFF_SCHEMAS[EvidenceBundle]
PLAN = HANDOFF_SCHEMAS[AnalysisPlan]
LOCK = HANDOFF_SCHEMAS[Lock]
SNAPSHOT = HANDOFF_SCHEMAS[DatasetSnapshot]
LITERATURE = HANDOFF_SCHEMAS[LiteratureBase]

PACK = HANDOFF_SCHEMAS[PaperPack]
PACK_FILE = "paper_pack.json"
MARKDOWN = f"{ENGINE_KEY}.manuscript_md/v1"
MARKDOWN_FILE = "paper.md"
PDF = f"{ENGINE_KEY}.manuscript_pdf/v1"
PDF_FILE = "paper.pdf"
SOURCES = f"{ENGINE_KEY}.sources/v1"
SOURCES_FILE = "paper_sources.zip"
FACTS = f"{ENGINE_KEY}.facts/v1"
FACTS_FILE = "facts.json"
