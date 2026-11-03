"""The settings of the hypothesis engine, edited by an admin through the Platform.

The Platform sends them with each run (``ctx.settings``); the defaults are the deployed values.
The models and their keys come with the run too. Values of one run (topic, domains, guidance)
are request params, not settings.
"""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field

LITERATURE_SOURCES = ("openalex", "crossref", "semantic_scholar", "arxiv")


class HypothesisSettings(BaseModel):
    # -- literature
    literature_sources: list[Literal["openalex", "crossref", "semantic_scholar", "arxiv"]] = Field(
        default_factory=lambda: list(LITERATURE_SOURCES), min_length=1
    )
    literature_max_results_per_query: int = Field(20, ge=1)
    literature_inter_query_delay_sec: float = Field(1.0, ge=0.0)
    literature_timeout_sec: float = Field(30.0, ge=1.0)
    literature_max_retries: int = Field(3, ge=1)
    literature_cache: bool = True
    literature_cache_dir: str = ".cache"
    #: Keep only papers dated on or before this day (the evaluation bench replays a past day).
    literature_published_before: date | None = None
    #: Contact address for the OpenAlex polite pool.
    openalex_email: str = ""

    # -- rapid review
    #: The search stops when its last round added fewer than this many eligible papers.
    saturation_k: int = Field(2, ge=1)
    #: The search does not stop before this many records are screened.
    min_screened: int = Field(20, ge=0)
    #: Most search rounds of one review; an unmet stopping rule after them is a gap.
    max_search_rounds: int = Field(3, ge=1)
    #: A first-screener score within this distance of 0.5 gets a second, independent screener.
    screening_band: float = Field(0.2, ge=0, le=0.5)
    #: Share of the other screened records that also gets a second screener, for the agreement.
    screening_sample: float = Field(0.2, ge=0, le=1)
    #: Agreement (Cohen's kappa) between the first and second screener below which the second
    #: screener also decides every other record of the call; kappa still below it afterwards is a
    #: gap of the review. The Cochrane rapid-review guidance gives 0.8 as the example of good
    #: agreement.
    screening_kappa_target: float = Field(0.8, ge=-1, le=1)
    #: Records per screening call.
    screening_batch: int = Field(10, ge=1)
    #: One call of the review model per card asks whether each effect quote supports what the
    #: card says; the answer is a known risk beside the card, never a reason to drop it.
    check_quote_support: bool = True
    #: A cell of the evidence map is conflicting when the cards of the less common direction
    #: (positive or negative) are at least this share of its cards.
    conflict_minority_share: float = Field(0.2, ge=0, le=0.5)

    # -- hypotheses
    #: The pool holds at least this many hypotheses on distinct exposure-outcome pairs, and so
    #: does the selected set; the floor is lower when the dictionary offers fewer testable
    #: pairs. An unmet floor is a gap, never a failed run.
    hypotheses_min: int = Field(4, ge=2)
