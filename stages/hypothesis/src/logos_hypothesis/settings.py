"""The settings of the hypothesis engine, edited by an admin through the Platform.

The Platform sends them with each run (``ctx.settings``); the defaults are the deployed values.
The models and their keys come with the run too. Values of one run (topic, domains, guidance)
are request params, not settings.
"""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field

LITERATURE_SOURCES = ("openalex", "semantic_scholar", "arxiv")


class HypothesisSettings(BaseModel):
    # -- screening and the final set
    min_relevance: float = Field(0.7, ge=0.0)
    min_quality: float = Field(0.5, ge=0.0)
    min_topic_score: float = Field(5.0, ge=0.0)
    novelty_check: bool = True
    #: Most papers kept for reading (best scores first); 0 keeps every paper that clears both bars.
    max_shortlist: int = Field(20, ge=0)
    #: Size of the final hypothesis set.
    min_hypotheses: int = Field(3, ge=2)
    max_hypotheses: int = Field(6, ge=2)
    #: Dataset runs: most characters of the variable list shown to the model.
    dataset_block_chars: int = Field(24_000, ge=2_000)
    #: Dataset runs: the exploration screen tests at most this many variable pairs on the
    #: exploration rows, waits this long for the runner, and shows the model this many patterns.
    explore_max_pairs: int = Field(40, ge=1)
    explore_timeout_seconds: float = Field(600.0, ge=1.0)
    explore_shown: int = Field(10, ge=1)

    #: Measured reviewer: when the precision of ``hypothesis_critique`` (``reviewer_precision``,
    #: copied from an eval report) is below its entry in ``reviewer_min_precision``, the review
    #: model's blocking findings are written as minor. Empty minimum = off.
    reviewer_min_precision: dict[str, float] = Field(default_factory=dict)
    reviewer_precision: dict[str, float] = Field(default_factory=dict)

    # -- runtime
    #: Repair rounds after a model answer fails its contract.
    repair_rounds: int = Field(2, ge=0)
    #: Parallel LLM calls inside a step.
    concurrency: int = Field(4, ge=1)

    # -- literature
    literature_sources: list[Literal["openalex", "semantic_scholar", "arxiv"]] = Field(
        default_factory=lambda: list(LITERATURE_SOURCES), min_length=1
    )
    literature_max_results_per_query: int = Field(20, ge=1)
    literature_inter_query_delay_sec: float = Field(1.0, ge=0.0)
    literature_timeout_sec: float = Field(30.0, ge=1.0)
    literature_max_retries: int = Field(3, ge=1)
    literature_cache: bool = True
    literature_cache_dir: str = ".cache"
    literature_default_year_min: int = Field(0, ge=0)
    #: Keep only papers dated on or before this day (the evaluation bench replays a past day).
    literature_published_before: date | None = None
    #: After the first screen: also read the references and citations of the best papers
    #: ("snowball"), and ask the model for a second round of queries ("snowball_requery").
    literature_expand: Literal["off", "snowball", "snowball_requery"] = "off"
    #: After the planned queries: an agent searches on its own, follows references and citations,
    #: and adds papers the plan missed. Off keeps the fixed list of queries.
    literature_scout: bool = False
    #: Most papers the scout may add to the corpus.
    literature_scout_max_add: int = Field(40, ge=1)
    #: Novelty check: an agent per hypothesis searches for prior work, reads abstracts and follows
    #: citations before it gives its verdict. Off keeps the fixed search and one judge call.
    novelty_probe: bool = False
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
    #: Records per screening call.
    screening_batch: int = Field(10, ge=1)
