"""The settings of the hypothesis engine, edited by an admin through the Platform.

The Platform sends them with each run (``ctx.settings``); the defaults are the deployed values.
The models and their keys come with the run too. Values of one run (topic, domains, guidance)
are request params, not settings.
"""

from __future__ import annotations

from datetime import date
from typing import Literal

from logos_contract.disclosure import DEFAULT_MIN_CELL
from pydantic import BaseModel, Field

LITERATURE_SOURCES = ("openalex", "crossref", "semantic_scholar", "arxiv")


class HypothesisSettings(BaseModel):
    #: A wide review can spend several million tokens before gap choice and claims take their
    #: turns. The run's own budget can still be smaller.
    stage_max_tokens: int = Field(8_000_000, gt=0)

    # -- literature
    literature_sources: list[Literal["openalex", "crossref", "semantic_scholar", "arxiv"]] = Field(
        default_factory=lambda: list(LITERATURE_SOURCES), min_length=1
    )
    literature_max_results_per_query: int = Field(20, ge=1)
    literature_inter_query_delay_sec: float = Field(1.0, ge=0.0)
    literature_timeout_sec: float = Field(30.0, ge=1.0)
    #: The most seconds one search call waits for one source. The sources are asked side by
    #: side, so a slow or failing source costs at most this, not the round; the queries it did not
    #: answer are recorded as such and asked again in a later round (``source_retries``). Raise it
    #: for a deep review of many queries on a slow source; 0 waits without a limit.
    literature_source_wait_sec: float = Field(300.0, ge=0.0)
    literature_max_retries: int = Field(3, ge=1)
    literature_cache: bool = True
    literature_cache_dir: str = ".cache"
    #: Keep only papers dated on or before this day (the evaluation bench replays a past day).
    literature_published_before: date | None = None
    #: Contact address for the OpenAlex polite pool.
    openalex_email: str = ""

    # -- rapid review
    #: How deep the literature review goes. ``brief`` answers what the design needs of each pair
    #: of the question: search rounds whose strings also ask for the confounding, the mechanism
    #: and the size of the effect, one screener, then a brief whose claims each rest on a card.
    #: ``systematic`` is the full rapid review: two screeners with their agreement, the stopping
    #: rule over up to ``max_search_rounds`` rounds and no brief. Both appraise every card, since
    #: the evidence map grades its cells from the appraisals, and both state in the PRISMA flow
    #: what they did not do.
    review_depth: Literal["brief", "systematic"] = "brief"
    #: The search stops when its last round added fewer than this many eligible papers.
    saturation_k: int = Field(2, ge=1)
    #: The search does not stop before this many records are screened.
    min_screened: int = Field(20, ge=0)
    #: Most search rounds of one review; an unmet stopping rule after them is a gap. Two is the
    #: default: the second round asks a failed source again or widens once. On live runs a third
    #: round cost minutes and changed no hypothesis, and a review that did not reach saturation
    #: says so. A study that needs a fuller review raises it.
    max_search_rounds: int = Field(2, ge=1)

    #: Most search rounds of a brief. The first round runs the strings of the protocol; a round
    #: after it starts only while a cell of the evidence map holds fewer than
    #: ``min_studies_per_cell`` studies, and refines the terms from what the last round found. One
    #: makes a brief a single round.
    brief_search_rounds: int = Field(3, ge=1)
    #: The stop rule of a brief, written into its protocol before the first round: another round
    #: runs while a testable cell of the map holds fewer placed studies than this. A study judged
    #: to measure another construct is related, not placed, and does not count.
    min_studies_per_cell: int = Field(3, ge=1)
    #: How many times a query that a source refused by a rate limit (or that was not sent because
    #: the source's breaker was open) is asked again, in a later round, before the failure stays a
    #: stated gap of the review.
    source_retries: int = Field(1, ge=0)
    #: The wait before the first such repeat, in seconds; it doubles for each further one.
    source_retry_wait_seconds: float = Field(60.0, ge=0)

    def search_rounds(self) -> int:
        """The rounds the review may run: ``brief_search_rounds`` for a brief."""
        return self.brief_search_rounds if self.review_depth == "brief" else self.max_search_rounds

    #: A search round after the first starts only while the stage has spent at most this share of
    #: its token cap, and screening, the first round's too, starts no new batch past it: what is
    #: screened stays and the other records are counted as not screened. The cards, the map and
    #: the hypotheses still need the rest. Past it the stopping rule is a gap of the review. The
    #: default is calibrated on a live run: screening cost about 650 tokens a record, so about 650
    #: records cost about 430 thousand tokens, on top of about 340 thousand the stage spends
    #: before them; the steps after the search took about 760 thousand of a two-million cap.
    search_budget_share: float = Field(0.5, gt=0, le=1)
    #: A review with at most this many records has every record screened by two screeners; a
    #: larger one has every fifth record screened by two, and by all when the agreement is low.
    screening_dual_limit: int = Field(300, ge=0)
    #: Agreement (Cohen's kappa) between the first and second screener below which, in a
    #: large review, the second screener also decides every other record of the call. The review
    #: states the agreement and this target. The Cochrane rapid-review guidance gives 0.8 as the
    #: example of good agreement.
    screening_kappa_target: float = Field(0.8, ge=-1, le=1)
    #: Records per screening call.
    screening_batch: int = Field(10, ge=1)
    #: Most records one search round screens. Code picks them in turn from the queries of the
    #: round, each in its sources' rank order, so every exposure x outcome pair gets its top
    #: hits; the others are counted in the PRISMA flow as not screened and are a gap of the
    #: review. A wide question composes hundreds of queries and thousands of records, which one
    #: stage cannot screen.
    max_screened_per_round: int = Field(400, ge=1)
    #: One review_round call starts no further card or appraisal batch once it has spent this
    #: share of the stage token cap, and returns what it did with what is left pending: the agent
    #: calls it again, or goes on with what is read. A single call can then not use the whole cap.
    review_round_share: float = Field(0.2, gt=0, le=1)
    #: The share of the stage token cap that no review_round batch may use: the agent reads the
    #: exploration evidence and builds the hypotheses with it. A round stops starting batches
    #: once the stage has this share or less left; the cards and appraisals still pending are then
    #: a stated limit of the review.
    review_reserve_share: float = Field(0.4, ge=0, lt=1)
    #: What the hypotheses and the set keep for themselves, and what the choice of gaps keeps
    #: before them: the review leaves both, the choice of gaps leaves the first. One proposal turn
    #: of a reasoning model takes minutes, and every turn sends again all that was read, so a
    #: part of seventeen turns of 20 to 40 thousand tokens can spend close to 700 thousand.
    #: A claims part of about thirty turns takes seven minutes or more, and the choice of the set
    #: comes at its end, so the reserve is what keeps the choice the agent's.
    claims_reserve_seconds: float = Field(600, ge=0)
    claims_reserve_tokens: int = Field(750_000, ge=0)
    gaps_reserve_seconds: float = Field(240, ge=0)
    gaps_reserve_tokens: int = Field(250_000, ge=0)
    #: The bounds of one model call that reads the literature (screening, a card, an appraisal, the
    #: concept and quote checks): the reply limit with its reasoning, the reasoning effort, the
    #: provider attempts and the seconds it may take. The deadline stays below the provider
    #: gateway's own limit, so a call that cannot finish ends as a failed part the round records.
    reading_output_tokens: int = Field(16_000, ge=1)
    reading_effort: Literal["minimal", "low", "medium", "high"] = "low"
    reading_attempts: int = Field(2, ge=1)
    reading_deadline_sec: float = Field(100, gt=0)
    #: Screening calls (a batch with its second and third screener) that run at the same time.
    screening_concurrency: int = Field(4, ge=1)
    #: While screening batches are out, the stage reports how far it is at least this often, in
    #: seconds: one batch runs two or three screeners in a row and can take minutes.
    progress_seconds: float = Field(30, gt=0)
    #: Cards filled at the same time: each is one call that fills it from its abstract, then the
    #: call that checks its quotes. The stage reports its progress after each card.
    #: More at once reads a wide round sooner and asks more of the model gateway at the same time.
    card_concurrency: int = Field(8, ge=1)
    #: A card of an included record whose source gives an open-access copy is read from that
    #: copy's methods and results as well as the abstract. False reads abstracts only.
    read_full_text: bool = True
    #: The only hosts a full text is fetched from (a host or any subdomain of it), on every
    #: request including each redirect. Any other host, and every private, loopback or link-local
    #: address, is refused and the card is read from the abstract.
    full_text_hosts: list[str] = Field(
        default_factory=lambda: [
            "europepmc.org",
            "ncbi.nlm.nih.gov",
            "arxiv.org",
            "biorxiv.org",
            "medrxiv.org",
            "plos.org",
            "plosone.org",
            "frontiersin.org",
            "mdpi.com",
            "biomedcentral.com",
            "springeropen.com",
            "peerj.com",
            "elifesciences.org",
            "zenodo.org",
            "osf.io",
        ]
    )
    #: The most bytes of one full-text response read; a larger one is dropped, not truncated.
    full_text_max_bytes: int = Field(5_000_000, ge=1_000)
    #: The most seconds one full-text fetch may take, redirects included.
    full_text_timeout_sec: float = Field(20.0, gt=0)
    #: The most characters of methods and results given to the card's model and quote check.
    full_text_max_chars: int = Field(30_000, ge=1_000)
    #: One call of the review model per card asks whether each effect quote supports what the
    #: card says; the answer is a known risk beside the card, never a reason to drop it.
    check_quote_support: bool = True
    #: One call of the review model per card asks whether each effect measures the concepts its
    #: card files it under; an effect judged about another construct is placed in no cell.
    check_concept_match: bool = True
    #: A cell of the evidence map is conflicting when, on one exposure column, the cards of the
    #: less common direction are at least this share of the cards that are positive or negative.
    conflict_minority_share: float = Field(0.2, ge=0, le=0.5)

    # -- hypotheses

    # -- exploration of the rows the dataset stage set aside for it
    #: False discovery rate over all the tests of a scan.
    exploration_fdr: float = Field(0.05, gt=0, lt=1)
    #: The level a test of what a stated role implies is read at, on the exploration rows
    #: (``logos_engine.refute``), after Holm's adjustment over its anchors where it applies.
    implication_level: float = Field(0.05, gt=0, lt=1)
    #: The power a test needs against the relation a role implies before seeing no relation
    #: counts against the role; with less the test is not informative.
    implication_power: float = Field(0.8, gt=0, lt=1)
    #: Complete rows a test of the scan needs; a test with fewer is skipped and counted.
    exploration_min_rows: int = Field(30, ge=3)
    #: Rows each arm of a two-valued exposure needs.
    exploration_min_cell: int = Field(DEFAULT_MIN_CELL, ge=1)
    #: How long a runner may take to answer the scan.
    exploration_job_timeout_seconds: int = Field(600, ge=1)

    # -- the harness
    #: The stage ends its repairs at its time limit (``engine.BUDGETS``): past it no task starts and
    #: the items still red are gaps of the stage, so a run ends in a time known beforehand.
    enforce_budgets: bool = True
    #: The most turns of the one repair task that owns the literature review: the agent writes the
    #: protocol, runs the rounds (one tool call each), maps and writes the brief itself, one tool
    #: call a turn. A round is one turn, so the review fits a few turns over the harness default.
    outcome_max_turns: int = Field(40, ge=1)
    #: The most of the stage's tokens an outcome may spend unless it declares its own share.
    outcome_budget_share: float = Field(0.7, gt=0, le=1)
    #: The task of the hypotheses and the set states the scientific objective (develop the question
    #: into hypotheses worth testing, the researcher's claim being one candidate) in place of the
    #: list of items to turn green. Off: the task is the list.
    outcome_tasks: bool = True
