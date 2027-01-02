"""The literature search of a question Workspace, held to the sources and the years its
configuration gives, for the agent and the survey alike."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any
from uuid import UUID

from logos_question.literature import build_literature
from logos_question.literature.models import LiteraturePort, SearchReport

from management.configuration.catalogue import CATALOGUE
from management.core.config import get_settings
from management.workspace.configuration import in_use
from management.workspace.models import Workspace
from management.workspace.record import study_reads

#: the open web among the sources: the model searches it itself, no index is asked
WEB = "web"


@dataclass(frozen=True)
class SearchSettings:
    """How the Platform's one search client asks each source. A source that needs a key and has
    none is built but not asked: the search records it as skipped."""

    literature_sources: tuple[str, ...]
    literature_timeout_sec: float = 20.0
    literature_max_retries: int = 2
    #: a source's whole share of one search call: longer than one request may take, or every
    #: answer is cut before it arrives
    literature_source_wait_sec: float = 30.0
    openalex_email: str = ""
    literature_inter_query_delay_sec: float = 0.0


def _client(app_state) -> LiteraturePort:
    """``app.state.question_literature`` when set (tests), else one client of every source the
    catalogue knows, shared by the process so each source keeps its own pace."""
    port = getattr(app_state, "question_literature", None)
    if port is None:
        settings = get_settings()
        keys = {
            "openalex": settings.logos_openalex_api_key,
            "semantic_scholar": settings.logos_semantic_scholar_api_key,
        }
        port = app_state.question_literature = build_literature(
            SearchSettings(tuple(s for s in CATALOGUE["literature.sources"].default if s != WEB)),
            api_keys={name: key.get_secret_value() for name, key in keys.items() if key},
        )
    return port


@dataclass(frozen=True)
class Literature:
    """What this Workspace may ask: ``sources``, the open ``web`` or not, and for a search the
    papers from ``year_min`` on (0: any). A paper asked for by its DOI or by a citation is taken
    whatever its year."""

    port: LiteraturePort
    sources: tuple[str, ...]
    year_min: int
    web: bool = True

    async def search(
        self, queries: Sequence[str], *, limit: int, year_min: int = 0
    ) -> tuple[SearchReport, dict[str, Any]]:
        """The report, and the filters the search ran with."""
        year_min = max(year_min, self.year_min)
        report = await self.port.search(
            list(queries),
            limit=limit,
            year_min=year_min,
            sources={q: self.sources for q in queries},
        )
        return report, {"limit": limit, "year_min": year_min, "sources": list(self.sources)}

    @property
    def follows_citations(self) -> bool:
        return hasattr(self.port, "chase")

    async def chase(
        self, seeds: Sequence[tuple[str, str]], directions: Sequence[str], *, limit: int
    ) -> SearchReport:
        return await self.port.chase(seeds, list(directions), limit=limit, only=self.sources)  # type: ignore[attr-defined]

    async def lookup(self, dois: list[str]) -> SearchReport:
        return await self.port.lookup(dois, only=self.sources)


async def literature_of(app_state, workspace_id: UUID) -> Literature:
    async with study_reads(app_state, workspace_id) as db:
        used = await in_use(db, await db.get(Workspace, workspace_id))
    named = used["literature.sources"]
    return Literature(_client(app_state), tuple(s for s in named if s != WEB), used.year_min,
                      web=WEB in named)  # fmt: skip
