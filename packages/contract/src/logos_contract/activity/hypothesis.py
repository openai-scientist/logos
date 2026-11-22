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
    review_round: int | None = Field(default=None, ge=1)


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
    issue: str | None = None
    review_round: int | None = Field(default=None, ge=1)


class LiteratureRequest(ContentPayload):
    """A query scheduled for one source in a search round."""

    KIND: ClassVar[str] = "literature.request"
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "key": "request:q1:openalex",
        "scope": "stage-04",
        "query_id": "q1",
        "source_id": "openalex",
        "review_round": 1,
    }

    query_id: str
    source_id: str
    review_round: int = Field(ge=1)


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
    review_round: int | None = Field(default=None, ge=1)
    round_hits: int | None = Field(default=None, ge=0)
    new_records: int | None = Field(default=None, ge=0)
    round_answered: bool | None = None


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
    protocol_version: int | None = Field(default=None, ge=1)
    exclusions: list[str] | None = None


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


class EligibilityDecision(ContentPayload):
    """A rapid review decision with one confidence score on the inclusion criteria."""

    KIND: ClassVar[str] = "screen.eligibility"
    EXAMPLE: ClassVar[dict[str, Any]] = {
        "key": "eligibility:W1",
        "scope": "stage-05",
        "id": "W1",
        "title": "Lost in the Middle",
        "citation": "Liu et al., 2023",
        "included": True,
        "score": 0.8,
        "review_round": 1,
        "protocol_version": 1,
    }

    id: str
    title: str
    citation: str
    included: bool
    score: float | None = Field(default=None, ge=0, le=1)
    reason: str | None = None
    venue: str = ""
    doi: str | None = None
    year: int | None = None
    title_only: bool = False
    review_round: int = Field(ge=1)
    protocol_version: int = Field(ge=1)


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


class Cluster(ContentModel):
    id: str
    title: str
    claim: str = ""
    card_ids: list[str]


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
    gaps: list[Gap] | None = None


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
    SearchStrategy,
    SearchQuery,
    SearchSources,
    LiteratureRequest,
    LiteratureBatch,
    LiteratureMerged,
    LiteratureCollected,
    ScreenCriteria,
    ScreenScored,
    ScreenRejected,
    ScreenKept,
    EligibilityDecision,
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
