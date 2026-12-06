"""Content events of the hypothesis stage: one kind per thing the run studio draws.

Event type ``hypothesis.<KIND>``; ``step_key`` is the engine step that produced it. Ids are the
engine's own: ``Q1`` (sub-question), ``card-<paper>`` (card), ``G1`` (gap), ``H1`` (hypothesis),
``T1``/``M2``/``S1`` (a debate thread: the Theorist's, Methodologist's or Skeptic's idea).
"""

from typing import Any, ClassVar, Literal

from pydantic import Field

from logos_contract.base import HYPOTHESIS_HYPOTHESES

from . import ContentModel, ContentPayload, register

ENGINE_KEY = HYPOTHESIS_HYPOTHESES.split(".")[0]

Risk = Literal["low", "medium", "high"]
Actor = Literal["strategist", "librarian", "theorist", "methodologist", "skeptic", "pi"]


# -- understand: goal, sub-questions, topic score -----------------------------------------------


class GoalField(ContentPayload):
    """One part of the research goal."""

    KIND: ClassVar[str] = "scope.goal"
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "key": "goal:problem",
        "scope": "stage-01",
        "field": "problem",
        "label": "Problem",
        "value": "Dense retrievers lose recall on documents over 8,000 tokens.",
    }

    field: Literal["title", "problem", "objective", "scope", "success"]
    label: str
    value: str


class SubQuestion(ContentModel):
    id: str
    text: str
    priority: int
    tests: str = ""
    covers: list[str] = []
    goal_link: str | None = None


class SubQuestionAdded(ContentPayload):
    KIND: ClassVar[str] = "problem.subquestion"
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "key": "sq:Q1",
        "scope": "stage-02",
        "sub_question": {
            "id": "Q1",
            "text": "Does BM25 keep recall where dense retrieval drops it?",
            "priority": 1,
            "tests": "recall@10 by document length",
            "covers": ["long documents"],
            "goal_link": "objective",
        },
    }

    sub_question: SubQuestion


class ScopeRisk(ContentModel):
    id: str
    sq_id: str
    text: str
    level: Risk


class RiskAdded(ContentPayload):
    KIND: ClassVar[str] = "problem.risk"
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "key": "risk:R1",
        "scope": "stage-02",
        "risk": {
            "id": "R1",
            "sq_id": "Q1",
            "text": "Few long-document benchmarks.",
            "level": "medium",
        },
    }

    risk: ScopeRisk


class TopicScores(ContentModel):
    novelty: float
    specificity: float
    feasibility: float


class TopicEvaluated(ContentPayload):
    """The model's prior on the topic, before any paper was read."""

    KIND: ClassVar[str] = "topic.evaluated"
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "key": "topic",
        "scope": "stage-02",
        "scores": {"novelty": 6, "specificity": 7, "feasibility": 8},
        "overall": 7.0,
        "threshold": 5.0,
        "reasons": {"novelty": "Hybrids are studied; long documents less so."},
        "advice": "Name the document lengths to compare.",
        "basis": "model judgement before any literature search",
        "waived": False,
    }

    scores: TopicScores
    overall: float
    threshold: float | None = None
    reasons: dict[str, str] = {}
    advice: str = ""
    basis: str
    #: True when a research lead's direction let a score below the threshold go on.
    waived: bool = False


# -- search: plan, queries, what each source returned ---------------------------------------------


class Strategy(ContentModel):
    id: str
    title: str
    why: str = ""


class SearchStrategy(ContentPayload):
    KIND: ClassVar[str] = "search.strategy"
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "key": "strategy:S1",
        "scope": "stage-03",
        "strategy": {"id": "S1", "title": "Benchmarks", "why": "Find long-document test sets."},
    }

    strategy: Strategy


class ProtocolConcept(ContentModel):
    key: str
    label: str
    #: The dataset columns that measure the concept; empty when the data has none.
    columns: list[str] = []
    #: The English words searched for the concept.
    terms: list[str] = []


class ProtocolLens(ContentModel):
    string: str
    cell: str = ""
    why: str = ""


class SearchProtocol(ContentPayload):
    """One version of the review protocol, sent when it is written and again when it is locked."""

    KIND: ClassVar[str] = "search.protocol"
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "key": "protocol",
        "scope": "stage-03",
        "version": 1,
        "locked": True,
        "question": "Does BM25 keep recall where dense retrieval drops it?",
        "kind_of_person": "",
        "stratum": "",
        "comparator": "dense retrieval",
        "exposures": [
            {"key": "bm25", "label": "BM25", "columns": ["method"], "terms": ["sparse retrieval"]}
        ],
        "outcomes": [
            {"key": "recall", "label": "Recall", "columns": ["recall_10"], "terms": ["recall"]}
        ],
        "inclusion": ["Empirical retrieval results"],
        "exclusion": ["Opinion pieces"],
        "year_min": 2015,
        "sources": ["openalex", "arxiv"],
        "search_strings": ["sparse retrieval recall"],
        "lenses": [],
        "amendment_reason": "",
    }

    version: int = Field(ge=1)
    locked: bool = False
    question: str = ""
    #: The kind of person a paper must study; the only part of the population that excludes.
    kind_of_person: str = ""
    #: Where the researcher's own rows sit; a comment that never excludes a paper.
    stratum: str = ""
    comparator: str = ""
    exposures: list[ProtocolConcept] = []
    outcomes: list[ProtocolConcept] = []
    inclusion: list[str] = []
    exclusion: list[str] = []
    year_min: int = 0
    sources: list[str] = []
    search_strings: list[str] = []
    lenses: list[ProtocolLens] = []
    amendment_reason: str = ""
    #: Coverage references of a brief: ``{min_studies_per_cell, max_rounds}``.
    stop_rule: dict[str, int] | None = None


class Query(ContentModel):
    id: str
    strategy_id: str
    text: str


class SearchQuery(ContentPayload):
    KIND: ClassVar[str] = "search.query"
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "key": "query:q1",
        "scope": "stage-03",
        "query": {"id": "q1", "strategy_id": "S1", "text": "long document retrieval benchmark"},
    }

    query: Query


class Source(ContentModel):
    id: str
    name: str


class SearchSources(ContentPayload):
    KIND: ClassVar[str] = "search.sources"
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "key": "sources",
        "scope": "stage-03",
        "sources": [{"id": "openalex", "name": "OpenAlex"}, {"id": "arxiv", "name": "arXiv"}],
        "delay_ms": 1000,
    }

    sources: list[Source]
    #: The pause between two requests to one source.
    delay_ms: int = Field(0, ge=0)


class LiteratureBatch(ContentPayload):
    """What one source returned for one planned query."""

    KIND: ClassVar[str] = "literature.batch"
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "key": "hits:q1:openalex",
        "scope": "stage-04",
        "query_id": "q1",
        "source_id": "openalex",
        "hits": 24,
    }

    query_id: str
    source_id: str
    hits: int = Field(ge=0)


class SourceRecord(ContentModel):
    source: str
    record_id: str
    citations: int
    has_doi: bool


class LiteratureMerged(ContentPayload):
    """A paper several sources returned, merged into one record."""

    KIND: ClassVar[str] = "literature.merged"
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "key": "merged:W1",
        "scope": "stage-04",
        "title": "Lost in the Middle",
        "records": [
            {"source": "OpenAlex", "record_id": "W1", "citations": 900, "has_doi": True},
            {"source": "arXiv", "record_id": "2307.03172", "citations": 0, "has_doi": False},
        ],
        "kept": "OpenAlex",
        "kept_record": "W1",
    }

    title: str
    records: list[SourceRecord]
    kept: str
    kept_record: str


class CollectedFile(ContentModel):
    name: str
    detail: str


class Expansion(ContentModel):
    queries: int
    hits: int


class LiteratureCollected(ContentPayload):
    KIND: ClassVar[str] = "literature.collected"
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "key": "collected",
        "scope": "stage-04",
        "raw": 240,
        "unique": 200,
        "duplicates": 40,
        "repeats": 12,
        "expansion": {"queries": 2, "hits": 18},
        "files": [{"name": "candidates.jsonl", "detail": "200 papers"}],
        "collected_at": "2026-10-22T08:00:00Z",
        "per_source": {"openalex": {"requests": 6, "papers": 150, "served_from_cache": 0}},
        "errors": [],
    }

    raw: int
    unique: int
    duplicates: int
    #: Duplicates that are not another source's record; None when it cannot be told.
    repeats: int | None = None
    expansion: Expansion
    files: list[CollectedFile] = []
    collected_at: str | None = None
    #: What each source did: ``{requests, papers, served_from_cache}``.
    per_source: dict[str, Any] = {}
    errors: list[Any] = []


# -- screen: criteria, scores, kept and rejected papers -----------------------------------------


class ScreenCriteria(ContentPayload):
    KIND: ClassVar[str] = "screen.criteria"
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "key": "criteria",
        "scope": "stage-05",
        "rules": ["Empirical retrieval results"],
        "relevance_min": 0.7,
        "quality_min": 0.6,
        "candidates": 200,
    }

    rules: list[str] = []
    relevance_min: float | None = None
    quality_min: float | None = None
    candidates: int | None = None


class ScreenFlow(ContentPayload):
    """The PRISMA 2020 counts of the screening so far and how well the two screeners agree, sent
    each time screenings are stored. Every count comes from the stored records."""

    KIND: ClassVar[str] = "screen.flow"
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "key": "flow",
        "scope": "stage-05",
        "identified": 240,
        "duplicates_removed": 40,
        "screened": 180,
        "not_screened": 20,
        "included": 30,
        "excluded": 150,
        "excluded_by_reason": {"wrong_outcome": 90, "wrong_population": 60},
        "kappa": 0.82,
        "kappa_target": 0.8,
        "screeners": 2,
        "dual_screened": 36,
        "disagreements": 4,
    }

    identified: int = 0
    duplicates_removed: int = 0
    screened: int = 0
    #: Unique records code left out of the screening (the round cap or the budget).
    not_screened: int = 0
    included: int = 0
    excluded: int = 0
    excluded_by_reason: dict[str, int] = {}
    #: Read on the title alone, as no source gave an abstract.
    title_only: int = 0
    #: Records whose final decision is the researcher's, against the screeners'.
    excluded_by_researcher: int = 0
    included_by_researcher: int = 0
    #: Screening decisions the researcher was shown at a check and answered, reversed or not.
    checked_by_researcher: int = 0
    #: Cohen's kappa of the first and second screener; None when too few records had both.
    kappa: float | None = None
    kappa_target: float | None = None
    #: Screeners per record: 1 in a brief, 2 in a systematic review.
    screeners: int = 1
    #: Records two screeners decided, and those they disagreed on (a third settled them).
    dual_screened: int = 0
    disagreements: int = 0


class ScreenPoint(ContentModel):
    id: str
    relevance: float
    quality: float


class ScreenScored(ContentPayload):
    """Scores of one screened batch (at most 48 points)."""

    KIND: ClassVar[str] = "screen.scored"
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "key": "points:1",
        "scope": "stage-05",
        "points": [{"id": "W1", "relevance": 0.9, "quality": 0.8}],
    }

    points: list[ScreenPoint]


class RejectedPaper(ContentModel):
    id: str
    title: str = ""
    venue: str = ""
    #: The shared word that made it match; empty when it was set aside for another reason.
    false_friend: str = ""
    reason: str
    decision: Literal["rejected", "below_cutoff", "unscored", "prefiltered"]


class ScreenRejected(ContentPayload):
    KIND: ClassVar[str] = "screen.rejected"
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "key": "rejected:W9",
        "scope": "stage-05",
        "paper": {
            "id": "W9",
            "title": "Dense packing of spheres",
            "venue": "",
            "false_friend": "dense",
            "reason": "About geometry, not retrieval.",
            "decision": "rejected",
        },
    }

    paper: RejectedPaper


class ShortlistPaper(ContentModel):
    id: str
    citation: str
    title: str
    venue: str = ""
    year: int | None = None
    relevance: float
    quality: float
    reason: str
    source: str = ""
    citations: int = 0
    doi: str | None = None


class ScreenKept(ContentPayload):
    KIND: ClassVar[str] = "screen.kept"
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "key": "kept:W1",
        "scope": "stage-05",
        "paper": {
            "id": "W1",
            "citation": "Liu et al., 2023",
            "title": "Lost in the Middle",
            "venue": "TACL",
            "year": 2023,
            "relevance": 0.9,
            "quality": 0.8,
            "reason": "Measures recall by position in long contexts.",
            "source": "openalex",
            "citations": 900,
        },
    }

    paper: ShortlistPaper


# -- extract: one knowledge card per paper ------------------------------------------------------


class Card(ContentModel):
    id: str
    paper_id: str
    citation: str
    cite_key: str | None = None
    title: str | None = None
    evidence_scope: str | None = None
    problem: str = ""
    method: str = ""
    data: str = ""
    metrics: str = ""
    findings: str = ""
    limitations: str = ""
    #: Fields the abstract does not say (sent as empty strings).
    unknown_fields: list[str] = []
    #: The abstract's own words behind each filled field.
    quotes: dict[str, list[str]] = {}
    #: What the reading is for (cell, mechanism, rival, method, hypothesis) and why, in the
    #: agent's words; empty when the agent gave no purpose.
    read_for_kind: str = ""
    read_for: str = ""
    #: The researcher's check of the findings against the paper: ``confirmed`` or ``set_aside``
    #: (a set-aside card is read by no cell); empty while unchecked. ``check_note`` holds their
    #: words.
    check: str = ""
    check_note: str = ""


class CardExtracted(ContentPayload):
    KIND: ClassVar[str] = "card.extracted"
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "key": "card:card-W1",
        "scope": "stage-06",
        "card": {
            "id": "card-W1",
            "paper_id": "W1",
            "citation": "Liu et al., 2023",
            "title": "Lost in the Middle",
            "evidence_scope": "abstract",
            "problem": "Models use long contexts unevenly.",
            "method": "Vary the position of the relevant passage.",
            "data": "NaturalQuestions multi-document QA",
            "metrics": "accuracy",
            "findings": "Accuracy is highest at the start and end.",
            "limitations": "",
            "unknown_fields": ["limitations"],
            "quotes": {"findings": ["performance is often highest when relevant information"]},
        },
    }

    card: Card


# -- synthesize: clusters, tensions, gaps -------------------------------------------------------


class Lifted(ContentModel):
    reason: str
    note: str = ""


class Cluster(ContentModel):
    id: str
    title: str
    claim: str = ""
    card_ids: list[str]
    #: The cell of the evidence map (``exposure x outcome``) the cluster is; empty when it is not
    #: one.
    cell: str = ""
    #: The ceiling of the cell's certainty and each downgrade that set it; ``lifted`` holds the
    #: downgrades the researcher judged not serious, with their note.
    certainty: str | None = None
    certainty_reasons: list[str] = []
    lifted: list[Lifted] = []


class SynthesisCluster(ContentPayload):
    KIND: ClassVar[str] = "synthesis.cluster"
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "key": "cluster:C1",
        "scope": "stage-07",
        "cluster": {
            "id": "C1",
            "title": "Lexical baselines",
            "claim": "BM25 holds recall on long documents.",
            "card_ids": ["card-W1"],
        },
    }

    cluster: Cluster


class SetAside(ContentModel):
    id: str
    card_ids: list[str]
    reason: str = ""


class SynthesisSetAside(ContentPayload):
    KIND: ClassVar[str] = "synthesis.set_aside"
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "key": "aside:A1",
        "scope": "stage-07",
        "aside": {"id": "A1", "card_ids": ["card-W7"], "reason": "A survey with no result."},
    }

    aside: SetAside


class SynthesisOverview(ContentPayload):
    KIND: ClassVar[str] = "synthesis.overview"
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "key": "overview",
        "scope": "stage-07",
        "text": "Lexical and dense retrieval trade recall for length.",
    }

    text: str


class TensionSide(ContentModel):
    claim: str
    card_ids: list[str]


class Tension(ContentModel):
    id: str | None = None
    between: list[str]
    text: str
    sides: list[TensionSide] | None = None


class SynthesisTension(ContentPayload):
    KIND: ClassVar[str] = "synthesis.tension"
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "key": "tension:X1",
        "scope": "stage-07",
        "tension": {
            "id": "X1",
            "between": ["C1", "C2"],
            "text": "Whether dense retrieval degrades with length.",
            "sides": [
                {"claim": "It degrades.", "card_ids": ["card-W1"]},
                {"claim": "It holds.", "card_ids": ["card-W2"]},
            ],
        },
    }

    tension: Tension


class Gap(ContentModel):
    id: str
    text: str
    #: Cards whose limitations point to it.
    from_: list[str] = Field(alias="from")
    sub_question_ids: list[str] = []
    why_prioritized: str | None = None
    #: The cell of the evidence map (``exposure x outcome``) the gap is in; empty when unknown.
    cell: str = ""


class SynthesisGap(ContentPayload):
    KIND: ClassVar[str] = "synthesis.gap"
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "key": "gap:G1",
        "scope": "stage-07",
        "gap": {
            "id": "G1",
            "text": "No comparison above 16,000 tokens.",
            "from": ["card-W1"],
            "sub_question_ids": ["Q1"],
            "why_prioritized": "It decides the main question.",
        },
    }

    gap: Gap


class RankedGap(ContentModel):
    gap_id: str
    priority: int
    text: str


class SynthesisRanked(ContentPayload):
    KIND: ClassVar[str] = "synthesis.ranked"
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "key": "ranking",
        "scope": "stage-07",
        "ranking": [{"gap_id": "G1", "priority": 1, "text": "No comparison above 16,000 tokens."}],
    }

    ranking: list[RankedGap]


# -- hypothesize: the debate, the set, novelty ---------------------------------------------------

Stance = Literal["propose", "test", "challenge", "refine", "defend", "concede"]


class Turn(ContentModel):
    """One turn of the debate. A hypothesis is a thread (``about``) that turns reply to."""

    id: str
    actor: Actor
    stance: Stance
    text: str
    about: str
    #: The engine perspective (``innovator``) and the debate round (0 = proposals).
    role: str
    round: int
    reply_to: str | None = None
    phase: Literal["critique", "answer", "review"] | None = None
    answers: list[str] | None = None
    note: str | None = None
    severity: Literal["fatal", "caveat"] | None = None
    flaw: str | None = None
    field: str | None = None
    card_id: str | None = None


class DebateTurn(ContentPayload):
    KIND: ClassVar[str] = "debate.turn"
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "key": "turn:innovator-h1",
        "scope": "stage-08",
        "turn": {
            "id": "innovator-h1",
            "actor": "theorist",
            "stance": "propose",
            "text": "Hybrid retrieval keeps recall above 16,000 tokens.",
            "about": "T1",
            "role": "innovator",
            "round": 0,
        },
    }

    turn: Turn


class Falsifier(ContentModel):
    text: str
    #: Where the prediction is wrong; a null end is open.
    zone: list[float | None]
    unit: str
    within: list[float] | None = None


class StandingObjection(ContentModel):
    by: Actor
    about: str
    severity: Literal["fatal", "caveat"] | None = None
    flaw: str | None = None
    field: str | None = None
    card_id: str | None = None
    text: str


class DraftedHypothesis(ContentModel):
    id: str
    statement: str
    short: str
    prediction: str
    outcome: str
    exposure: str = ""
    estimand: str = ""
    method: str = ""
    sub_question: str = ""
    gap: str
    novelty: str
    rationale: str
    falsify: Falsifier
    evidence_refs: list[str]
    conditions: str | None = None
    limitations: Any = None
    risk: str | None = None
    tension_ids: list[str] = []
    #: The debate threads it is built from (``T1``, ``M2``).
    from_: list[str] = Field(default=[], alias="from")
    merge_note: str | None = None
    contested: list[StandingObjection] = []
    caveats: list[StandingObjection] = []
    kept_by_reviewer: str | None = None
    evidence_support: str | None = None
    quantities: list[dict[str, Any]] = []
    #: The cell of the evidence map (``exposure x outcome``) it tests, so a client can link it to
    #: the gap and the cards of that cell; empty when it tests none.
    cell: str = ""


class HypothesisDrafted(ContentPayload):
    KIND: ClassVar[str] = "hypothesis.drafted"
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "key": "hypothesis:H1",
        "scope": "stage-08",
        "hypothesis": {
            "id": "H1",
            "statement": "BM25+dense fusion beats dense retrieval on recall@10 above 16k tokens.",
            "short": "BM25+dense fusion beats dense retrieval on recall@10 above 16k tokens.",
            "prediction": "> 0",
            "outcome": "recall@10 difference",
            "gap": "G1",
            "novelty": "No study compares fusion above 16k tokens.",
            "rationale": "Lexical matching does not decay with length.",
            "falsify": {
                "text": "The 95% interval of the difference includes or falls below 0.",
                "zone": [None, 0],
                "unit": "recall@10 difference",
            },
            "evidence_refs": ["card-W1"],
            "from": ["T1"],
            "evidence_support": "supported",
        },
    }

    hypothesis: DraftedHypothesis


class IdeaSetAside(ContentPayload):
    """A debate candidate the final set leaves out, with why."""

    KIND: ClassVar[str] = "idea.set_aside"
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "key": "idea:M2",
        "scope": "stage-08",
        "idea_id": "M2",
        "kind": "held_back",
        "statement": "Chunk size explains the drop.",
        "reason": "Held back: the Skeptic's objection stands (unsupported).",
    }

    idea_id: str
    kind: Literal["held_back", "not_used"]
    statement: str
    reason: str


class HypothesisSelected(ContentPayload):
    KIND: ClassVar[str] = "hypothesis.selected"
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "key": "selected:H1",
        "scope": "stage-08",
        "hypothesis_id": "H1",
    }

    hypothesis_id: str


class Novelty(ContentModel):
    novel: bool
    closest: str
    similarity: float
    searched: bool = True
    verdict: str | None = None
    reason: str | None = None


class HypothesisChecked(ContentPayload):
    KIND: ClassVar[str] = "hypothesis.checked"
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "key": "checked:H1",
        "scope": "stage-08",
        "hypothesis_id": "H1",
        "novelty": {
            "novel": True,
            "closest": "Liu et al., 2023",
            "similarity": 0.18,
            "searched": True,
            "verdict": "open",
            "reason": "It tests position, not fusion.",
        },
        "assessment": "model judgement, not proof of novelty",
    }

    hypothesis_id: str
    novelty: Novelty
    assessment: str


class RuleChecked(ContentPayload):
    KIND: ClassVar[str] = "rule.checked"
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "key": "rule:5",
        "scope": "stage-08",
        "rule": 5,
        "state": "pass",
        "detail": "every hypothesis states its falsification criteria",
    }

    rule: int
    state: Literal["pass", "fail"]
    detail: str


# -- verify: the argument map as a graph and a research canvas -----------------------------------


class MapNode(ContentModel):
    """An entity of the semantic graph: question, evidence, claim, gap, hypothesis, ..."""

    id: str
    type: str


class MapNodeAdded(ContentPayload):
    KIND: ClassVar[str] = "map.node"
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "key": "node:C1",
        "scope": "stage-09",
        "node": {"id": "C1", "type": "claim", "text": "BM25 holds recall on long documents."},
    }

    node: MapNode


class MapEdge(ContentModel):
    id: str
    relation: str
    from_: str = Field(alias="from")
    to: str


class MapEdgeAdded(ContentPayload):
    KIND: ClassVar[str] = "map.edge"
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "key": "edge:E1",
        "scope": "stage-09",
        "edge": {
            "id": "E1",
            "relation": "supports",
            "from": "card-W1",
            "to": "C1",
            "status": "judged",
            "rationale": "The card reports stable BM25 recall.",
            "provenance": "argument map",
        },
    }

    edge: MapEdge


class CanvasPiece(ContentModel):
    id: str
    status: str | None = None


class CanvasPieceAdded(ContentPayload):
    KIND: ClassVar[str] = "canvas.piece"
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "key": "piece:problem",
        "scope": "stage-09",
        "piece": {
            "id": "problem",
            "status": "filled",
            "items": ["Recall drops on long documents."],
        },
    }

    piece: CanvasPiece


KINDS: list[type[ContentPayload]] = [
    GoalField,
    SubQuestionAdded,
    RiskAdded,
    TopicEvaluated,
    SearchProtocol,
    SearchStrategy,
    SearchQuery,
    SearchSources,
    LiteratureBatch,
    LiteratureMerged,
    LiteratureCollected,
    ScreenCriteria,
    ScreenFlow,
    ScreenScored,
    ScreenRejected,
    ScreenKept,
    CardExtracted,
    SynthesisCluster,
    SynthesisSetAside,
    SynthesisOverview,
    SynthesisTension,
    SynthesisGap,
    SynthesisRanked,
    DebateTurn,
    HypothesisDrafted,
    IdeaSetAside,
    HypothesisSelected,
    HypothesisChecked,
    RuleChecked,
    MapNodeAdded,
    MapEdgeAdded,
    CanvasPieceAdded,
]

register(ENGINE_KEY, KINDS)
