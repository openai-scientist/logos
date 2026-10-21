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
    #: Check by a typed decision that each cited card supports the claim it is cited for.
    claim_support_check: bool = True
    #: Most papers kept for reading (best scores first); 0 keeps every paper that clears both bars.
    max_shortlist: int = Field(20, ge=0)
    #: Size of the final hypothesis set: every hypothesis that survives the debate, within these.
    min_hypotheses: int = Field(3, ge=2)
    max_hypotheses: int = Field(6, ge=2)
    #: Each perspective answers the others this many times, then a judge ranks them.
    debate_rounds: int = Field(1, ge=0)
    prompt_domain: Literal["ml", "hep", "biology", "se"] = "ml"
    #: Dataset runs: most characters of the variable list shown to the model.
    dataset_block_chars: int = Field(24_000, ge=2_000)

    # -- runtime
    #: Stage-level retries after the LLM retries are exhausted.
    stage_max_retries: int = Field(2, ge=0)
    stage_retry_delay_sec: float = Field(30.0, ge=0.0)
    #: Parallel LLM calls inside a step.
    concurrency: int = Field(4, ge=1)

    # -- LLM transport
    llm_timeout_sec: float = Field(120.0, ge=1.0)
    llm_max_retries: int = Field(6, ge=1)
    llm_retry_base_delay_sec: float = Field(5.0, ge=0.0)
    llm_temperature: float = Field(0.4, ge=0.0)
    llm_max_tokens: int = Field(4096, ge=1)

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
