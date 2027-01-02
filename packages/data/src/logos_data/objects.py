"""The objects of the data core. Each has an identifier computed from its content, a version and the
identifiers of the objects it is based on, so the same file read with the same settings gives the
same identifiers and a finding traces back to the data version and the seal it read."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

#: what a reader sees where a reason was asked for and none was written
NO_REASON = "no reason given"
Status = Literal["error", "signal", "unknown"]
Part = Literal["all", "exploration"]
Source = Literal["library", "agent", "rejected"]
ExecutionStatus = Literal["succeeded", "failed"]
OutputStatus = Literal["shown", "partial", "withheld"]
#: a record written before the two statuses: its one ``status`` read as the two
_LEGACY_RUN_STATUS: dict[str, tuple[str, str, str | None]] = {
    "ok": ("succeeded", "shown", None),
    "withheld": ("succeeded", "withheld", None),
    "failed": ("failed", "withheld", None),
    "timeout": ("failed", "withheld", "timeout"),
    "sandbox_unavailable": ("failed", "withheld", "sandbox_unavailable"),
}
#: ``in_fold``: a step that learns from the data, never in layer 2, handed on as "learn inside
#: the fold" instead.
StepState = Literal["proposed", "approved", "rejected", "in_fold"]
StepClass = Literal["format", "value", "rows", "outcome"]
Method = Literal["none", "random", "tail_by_order", "by_time", "by_group"]


def digest(value: Any) -> str:
    """The sha256 of ``value`` written as canonical JSON."""
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class Stored(BaseModel):
    """What every object of the study record carries. ``id`` is set from the content (every field
    but ``id``), so two objects with the same content have the same identifier."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = ""
    version: int = 1
    based_on: list[str] = []

    def model_post_init(self, _context: Any) -> None:
        if not self.id:
            content = self.model_dump(mode="json", exclude={"id"})
            prefix = type(self).__name__.lower()
            object.__setattr__(self, "id", f"{prefix}-{digest(content)[:16]}")


class DatasetVersion(Stored):
    """Layer 0 (the raw bytes, by their sha256) read into layer 1 by one reader in one
    environment. The identifier depends on the raw bytes, the reader, its options and the
    environment, not on when it was read."""

    raw_sha256: str
    source: str
    license: str | None = None
    reader: str
    reader_options: dict[str, Any] = {}
    tier1_sha256: str
    environment: dict[str, str]
    rows: int
    columns: int


class Column(Stored):
    name: str
    storage_type: str
    role_suggested: str
    role_confirmed: str | None = None
    scale: str | None = None
    distinct: int | None = None  # not counted for the outcome before the seal
    missing: int
    missing_share: float
    value_labels: dict[str, str] = {}
    declared_missing: list[str] = []


class Finding(Stored):
    """What one check found. ``status`` stays ``unknown`` until someone classifies it as an error
    or a signal; ``part`` says which rows were read, ``reads_outcome`` whether the outcome's values
    were among them. ``source``: a check of the library, the agent (with its evidence in
    ``based_on``) or ``rejected`` (a later version of a finding someone rejected with evidence: it
    stays readable). ``reason``: why it was classified or rejected."""

    check: str
    check_version: str
    kind: str
    params: dict[str, Any] = {}
    seed: int | None = None
    columns: list[str] = []
    counts: dict[str, Any] = {}
    statistics: dict[str, Any] = {}
    status: Status = "unknown"
    part: Part = "all"
    reads_outcome: bool = False
    source: Source = "library"
    reason: str | None = None
    # the Workspace's runs of code and looks at the outcome when the agent added or rejected it,
    # counted from the record; empty on a finding of the library (and then not in its id)
    attempts: dict[str, int] = {}

    def model_post_init(self, _context: Any) -> None:
        if not self.id:
            skip = {"id"} if self.attempts else {"id", "attempts"}
            content = self.model_dump(mode="json", exclude=skip)
            object.__setattr__(self, "id", f"finding-{digest(content)[:16]}")


class Constraint(Stored):
    """A rule the later stages must keep, with the findings it rests on in ``based_on``."""

    kind: str
    columns: list[str] = []
    value: Any = None
    #: the agent's own reading, which no source and nobody confirmed
    assumed: bool = Field(default=False, exclude_if=lambda value: not value)


class Seal(Stored):
    """The decision of which rows stay aside for confirmation, fixed before any look at the
    outcome. The digests are of the sorted row positions of each part. ``columns``: the column
    that orders the rows (``tail_by_order``, optional; ``by_time``), or the columns whose values
    together name a group (``by_group``)."""

    method: Method
    fraction: float = Field(ge=0, lt=1)
    columns: list[str] = []
    #: a value of one of ``columns`` means nothing without the others (pupil 3 of one school is
    #: not pupil 3 of the next): rows are alike only where all match. Else, as when machines
    #: share a processor or a card, rows that share any one of them may be alike
    together: bool = Field(default=False, exclude_if=lambda value: not value)
    # the content sealed: one seal per raw file and per readable table, whatever their name, and
    # per set of rows whatever their order (``rows_sha256``, ``seal.rows_sha256``)
    raw_sha256: str
    tier1_sha256: str
    rows_sha256: str = ""
    seed: int
    rows: int
    exploration_rows: int
    confirmation_rows: int
    exploration_digest: str
    confirmation_digest: str
    label: Literal["confirmatory", "exploratory"]
    # the categorical outcome whose class shares each part keeps (``seal.confirmation_mask``)
    strata: str | None = None
    # the one format the ordering column's dates were read by; None: numbers, no column, or each
    # cell read on its own, as every seal made before this field was
    date_format: str | None = None
    #: a by_group seal passes over a group too large for what is left of ``fraction``; False: every
    #: seal made before, whose rows must stay the ones it drew
    fitted: bool = Field(default=False, exclude_if=lambda value: not value)


class Look(Stored):
    """One read of the outcome's values: which check, which columns, which rows (by digest), how
    many comparisons it made. ``sequence`` numbers the looks of a record, so two equal reads are
    two looks."""

    check: str
    columns: list[str]
    seal: str
    rows_read: int
    rows_digest: str
    comparisons: int = Field(ge=1)
    sequence: int = Field(ge=0)


class Prediction(Stored):
    """What the researcher expects of the outcome before a chart of it is shown: the columns
    expected to beat the noise bar, and a note in their words. ``sequence`` numbers the
    predictions of a record, so two equal predictions are two."""

    seal: str
    columns: list[str]  # the columns the chart will show against the outcome
    expected: list[str] = []
    note: str = ""
    sequence: int = Field(ge=0)


class Lineup(Stored):
    """A chart of the outcome against one column shown among copies drawn with the outcome
    shuffled. Which panel is the real one is not stored: it follows from the look."""

    look: str
    column: str
    panels: int = Field(ge=2)


class LineupChoice(Stored):
    """The panel the researcher picked as the real one, and whether it was."""

    lineup: str
    chosen: int = Field(ge=0)
    real: int = Field(ge=0)
    found: bool


class Evidence(Stored):
    """A computation that backs a decision on a finding: the code that ran and what it returned
    (numbers, never rows)."""

    code: str
    result: dict[str, Any]
    author: str


class Run(Stored):
    """One call of the agent's code in its sandbox: the command, the tables the sandbox held (file
    name to sha256), the image, how it ended and what it returned after the disclosure check
    (``output``, cells and statistics, never rows; None when withheld). ``sequence`` numbers the
    runs of a record, so two equal calls are two runs. ``based_on``: the data version it ran on."""

    command: str
    tables: dict[str, str] = {}
    image: str
    execution_status: ExecutionStatus  # how the code ran, by its exit code
    output_status: OutputStatus  # what of its output may be shown
    reason_code: str | None = None  # the rule that held the output back, or why it failed
    exit_code: int | None = None
    output: dict[str, Any] | None = None
    output_sha256: str | None = None
    reads_outcome: bool = False
    sequence: int = Field(ge=0)
    #: the agent's tool call that ran it, so the registry is matched to the calls by id (left
    #: out when unknown, so a run recorded before keeps its id)
    call_id: str | None = Field(default=None, exclude_if=lambda value: value is None)
    #: the columns of the data it could read (left out when unknown, as ``call_id``)
    columns: list[str] | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="before")
    @classmethod
    def _two_statuses(cls, data: Any) -> Any:
        """A run written with the one ``status`` of before reads as the two statuses."""
        if isinstance(data, dict) and "status" in data and "execution_status" not in data:
            data = dict(data)
            executed, output, code = _LEGACY_RUN_STATUS[data.pop("status")]
            data.update(execution_status=executed, output_status=output)
            data.setdefault("reason_code", code)
        return data

    @property
    def status(self) -> str:
        """Read only, from the two statuses, for the readers of before: ``ok`` when the code ran
        and some of its output may be shown (a run that may be cited), else ``failed`` or
        ``withheld``. Never stored."""
        if self.execution_status != "succeeded":
            return "failed"
        return "withheld" if self.output_status == "withheld" else "ok"


class Limitation(Stored):
    """A limit of what was checked on a data version, listed on the quality card (verify).
    ``columns``: the columns it limits (empty: the whole data version)."""

    kind: str
    text: str
    columns: list[str] = []


class NumberWarning(Stored):
    """A text the agent wrote states numbers that nothing it cites gives: the text is kept and
    this says which. ``about``: the object that holds the text. ``based_on``: ``about`` and what
    it cites (runs, findings, a document), where the right numbers are."""

    about: str
    numbers: list[str]


class Document(Stored):
    """A source document of the column dictionary (a codebook, the official description, a file
    the researcher gave), kept by the sha256 of its text. ``file_sha256``: the hash of the file
    the text was read from, when there was a file."""

    name: str
    source: str
    sha256: str
    text: str
    file_sha256: str | None = None

    def model_post_init(self, _context: Any) -> None:
        if not self.id:
            skip = {"id"} if self.file_sha256 else {"id", "file_sha256"}
            content = self.model_dump(mode="json", exclude=skip)
            object.__setattr__(self, "id", f"document-{digest(content)[:16]}")


ExtractKind = Literal["column_meaning", "unit", "code", "timing", "sampling", "collection", "other"]


class DocumentExtract(Stored):
    """One thing a document says about the data, with the words that say it: ``quote`` is in the
    document word for word (checked by code) and ``start`` is where. ``code``: the value of a
    column a ``code`` entry explains."""

    kind: ExtractKind
    columns: list[str] = []
    content: str
    code: str | None = None
    document: str  # the document's sha256
    quote: str
    start: int | None = None
    by: str


class ColumnMeaning(Stored):
    """What a column means: meaning, unit, role, and the quote of a document that says so. A quote
    found in the document (``sourced``) is checked by code; one not found leaves the column
    "no source". ``confirmed_by``: the person who confirmed the role (a later version)."""

    column: str
    meaning: str
    unit: str | None = None
    role: str
    document: str | None = None  # the document's sha256
    quote: str | None = None
    sourced: bool = False
    proposed_by: str
    confirmed_by: str | None = None
    #: a date written with figures: whether the day comes before the month, as who read the source
    #: says; None when nobody said
    day_first: bool | None = Field(default=None, exclude_if=lambda value: value is None)
    #: ``day_first`` is the agent's own reading, which no source and nobody confirmed
    order_assumed: bool = Field(default=False, exclude_if=lambda value: not value)
    #: someone went through its values and said which are no answer of their own, or that all are;
    #: of a number, what must hold for every value
    levels_read: bool = Field(default=False, exclude_if=lambda value: not value)


class Step(Stored):
    """One cleaning step of layer 2 as the Working Revision keeps it: what it does (``kind``,
    ``columns``, ``params``), the findings it answers, why, and who reviewed it. The core never
    stores a step: it computes a proposal or a review and the platform commits it to the next
    revision. ``derived_from``: the columns the parameters were computed from. ``locality``: the
    result of the row-locality test. ``learns``: set on a step handed on to the fold because it
    learns from other rows of the data (or of the outcome, for a step on the outcome).

    Three things a step keeps apart: its ``evidence`` (the objects of the record that say the
    treatment is right: a meaning quoted from a document, a run of code, an answer of fact from
    whoever knows the source), its decision (``kind``, ``params``, ``reason``, by
    ``proposed_by``) and its approval (``approved_by``: the researcher, or the agent where the
    Workspace's mode lets it decide). ``basis`` is ``evidence`` when it cites any, else
    ``assumption``; an approval never changes it, and a step applied on an assumption carries
    the assumption to the handoff as a limitation."""

    kind: str
    step_class: StepClass
    columns: list[str]
    params: dict[str, Any] = {}
    derived_from: list[str] = []
    findings: list[str] = []
    reason: str
    proposed_by: str
    state: StepState = "proposed"
    reviewer: str | None = None
    review_reason: str | None = None
    locality: dict[str, Any] = {}
    # the looks at the outcome a person or the agent saw when it was proposed, and the label of a
    # step proposed after one (its review needs a reason)
    looks: int = Field(0, ge=0)
    label: str | None = None
    learns: Literal["data", "outcome"] | None = None
    learned_from: str | None = None
    evidence: list[str] = []
    basis: Literal["evidence", "assumption"] = "assumption"
    approved_by: Literal["researcher", "agent"] | None = None


class CleanVersion(Stored):
    """Layer 2: layer 1 plus the approved steps of the Working Revision. The identifier is the
    hash of layer 1's hash, the recipe and the suite version, so the same recipe on the same table
    is the same version. ``number`` counts the clean versions of the data version when this one
    was made. The steps rejected on the way are kept by the Working Revision."""

    dataset_version: str
    tier1_sha256: str
    recipe: list[dict[str, Any]]
    recipe_sha256: str
    suite_version: str
    tier2_sha256: str
    number: int
    branch: str = "main"
    outcome: str | None = None
    #: Every column declared an outcome when it was made, ``outcome`` first: no step saw one.
    outcomes: list[str] = []
    rows: int
    columns: int

    def outcome_columns(self) -> list[str]:
        """The columns its steps were kept from; a version recorded before ``outcomes`` was
        kept from its one ``outcome``."""
        if self.outcomes:
            return list(self.outcomes)
        return [] if self.outcome is None else [self.outcome]

    def model_post_init(self, _context: Any) -> None:
        if not self.id:
            key = version_key(self.tier1_sha256, self.recipe_sha256, self.suite_version)
            object.__setattr__(self, "id", f"cleanversion-{key[:16]}")


def version_key(tier1_sha256: str, recipe_sha256: str, suite_version: str) -> str:
    return digest([tier1_sha256, recipe_sha256, suite_version])


class Coverage(Stored):
    """The coverage card: for each kind of error of the catalogue, ``checked`` (by which checks),
    ``not_applicable`` (why) or ``unchecked``. ``see_also``: the unknown findings that touch no
    column in use, listed instead of limiting the label."""

    target: str
    suite_version: str
    entries: list[dict[str, Any]]
    see_also: list[dict[str, Any]] = []


Certainty = Literal["settled", "uncertain"]


class DataContext(Stored):
    """Where the data come from, settled by the agent with its evidence (Datasheets for Datasets,
    Gebru et al. 2021): the ``domain``, the ``evidence`` (each item points to an object of the
    record: a column, a finding, a document and a quote of it, the researcher's own words), the
    ``alternatives`` weighed and why each was set aside, the ``certainty`` (``settled`` or
    ``uncertain``) and the ``datasheet`` (who made the data, why, how the rows were sampled, the
    unit of observation; ``unknown`` where nobody knows). No person has to confirm it; a person
    corrects it at any time. A new version is based on the one before; ``reason`` says why it
    changed.

    ``domain_source``: ``documented`` when a document, the researcher's answer or their message
    is among the evidence, else ``inferred`` (the agent read it from the columns and findings).
    ``unknowns``: what stays open after the search, each with what it implies. ``history``: what
    was done to the data before it came, an axis apart from its quality: ``raw`` only on evidence
    that says the file is the source as collected, never from the absence of traces; ``cleaned``
    when a source says so or ``prior_processing`` names an operation with its evidence; else
    ``unknown``."""

    domain: str
    evidence: list[dict[str, Any]]
    alternatives: list[dict[str, str]] = []
    certainty: Certainty
    datasheet: dict[str, str] = {}
    by: str
    reason: str | None = None
    domain_source: Literal["documented", "inferred"] = "inferred"
    unknowns: list[dict[str, str]] = []
    history: Literal["raw", "cleaned", "unknown"] = "unknown"
    history_evidence: list[dict[str, Any]] = []
    prior_processing: list[dict[str, Any]] = []
    #: the understanding of the data, one item per topic of ``UNDERSTANDING`` (``logos_dataset
    #: .context``), each {topic, conclusion, evidence, confidence, unknowns, implication}
    understanding: list[dict[str, Any]] = []
    #: the column whose groups the researcher's question compares, as the agent read their words
    compares: str = Field(default="", exclude_if=lambda value: not value)


class ParamsChange(Stored):
    """A change of one threshold of this Workspace's ``Params``: the ``field``, its ``old`` and
    ``new`` values, why (``reason``), who (``by``) and the ``number`` of the change in the record.
    The Study Record row that holds it says when."""

    field: str
    old: Any
    new: Any
    reason: str
    by: str
    number: int


class Verification(Stored):
    """The verification of a clean version: the five conditions, each with whether it holds and why,
    the rebuilt hash, the limitations and the label."""

    clean_version: str
    conditions: list[dict[str, Any]]
    rebuilt_sha256: str | None
    limitations: list[dict[str, Any]]
    clean: bool
    label: str


Claim = Literal["exploratory_uncorrected", "corrected"]
Learning = Literal["local", "data", "outcome"]


class Feature(Stored):
    """A new column of the view layer, never a change of a column that exists: its ``formula``
    (``kind`` and ``params`` over the source ``columns``), why, and how it learns: ``local`` (row
    by row), ``data`` (from the other rows) or ``outcome`` (from the outcome, on the exploration
    rows only, through one ``look``). ``after_outcome``: proposed once the outcome had been looked
    at. ``runs`` and ``looks``: how many runs and looks the study record held then. ``claim``
    stays ``exploratory_uncorrected`` until a run that reports its method and number of tests
    (``correction``) corrects it. A change of state is a new version based on the one before."""

    name: str
    kind: str
    columns: list[str]
    params: dict[str, Any] = {}
    formula: str
    reason: str
    proposed_by: str
    clean_version: str
    learning: Learning
    label: str
    learned_from: Part | None = None
    look: str | None = None
    rows_digest: str | None = None
    locality: dict[str, Any] = {}
    after_outcome: bool
    runs: int = Field(ge=0)
    looks: int = Field(ge=0)
    claim: Claim = "exploratory_uncorrected"
    correction: dict[str, Any] = {}
    state: StepState = "proposed"
    reviewer: str | None = None
    review_reason: str | None = None


#: What is left of a pattern after the test of another explanation.
Standing = Literal["holds", "weaker", "falls", "cannot_tell"]


PatternStatus = Literal[
    "pending", "relevant", "not_relevant", "unstable", "duplicate", "rejected", "opportunity"
]


class Pattern(Stored):
    """A pattern the exploration found: what it is, the ``run`` that computed it, its columns and
    its size (rows), with the open question it raises (generated after looking). ``runs`` and
    ``looks`` as for a feature; ``claim`` as for a feature. ``challenge``: the other explanation
    of it the agent tried to break it with, and what came out; ``challenge_run``: its run;
    ``stands``: what is left of the pattern after it.

    ``status``: where the pattern stands in the registry of candidates, set by the agent with
    its ``status_reason`` and ``status_evidence`` (runs, findings, documents of the record):
    ``pending`` until assessed; ``relevant``, ``not_relevant``, ``unstable`` (it does not hold
    when the rows are drawn again), ``duplicate`` (of ``duplicate_of``), ``rejected``, or
    ``opportunity`` (worth a research question; never one by itself). The run and the first
    version stay in the record whatever the status."""

    description: str
    run: str
    columns: list[str]
    size: int = Field(ge=0)
    question: str | None = None
    challenge: str | None = None
    challenge_run: str | None = None
    stands: Standing | None = None
    reads_outcome: bool
    after_outcome: bool
    runs: int = Field(ge=0)
    looks: int = Field(ge=0)
    claim: Claim = "exploratory_uncorrected"
    correction: dict[str, Any] = {}
    proposed_by: str
    status: PatternStatus = "pending"
    status_reason: str | None = None
    status_evidence: list[str] = []
    duplicate_of: str | None = None


class Multiverse(Stored):
    """The main numbers (rows, missing share, medians) of a data version under every combination
    of the reasonable recipes its branches offer, at most ``cap``; a number that moves much between
    them is a limitation. No outcome is read."""

    dataset_version: str
    choices: list[dict[str, Any]]
    combinations: int
    cap: int
    universes: list[dict[str, Any]]
    columns: list[str]
    limitations: list[dict[str, Any]]


#: how a design input says a column's value is written too late to predict or adjust with
TOO_LATE = ("after_time_zero", "at_outcome")


class TimingAnswer(Stored):
    """An answer of a study made before the statements (``logos_data.statements``): nothing writes
    it now, and only the platform's reader of older studies reads it."""

    column: str
    known_before: bool
    reason: str
    by: str
    sure: bool = True


class PurposeView(Stored):
    """Layer 3: the columns and rows of a clean version chosen for one purpose, each row filter
    with why. ``tier3_sha256`` is the hash of the table the view gives."""

    clean_version: str
    name: str
    purpose: str
    columns: list[str]
    filters: list[dict[str, Any]] = []
    reason: str
    by: str
    rows: int
    tier3_sha256: str


class PhaseEntered(Stored):
    """The Workspace entered a phase (``phase`` and ``from_phase`` are keys of its ``plan``, the
    kind whose phases they are: one record may hold the records of a pinned input of another
    kind, whose phases never move with these); the last one of a plan names its current phase.
    ``reason``: why, required to go back. ``by``: who. ``number``: the count of phase changes, so
    two entries of one phase differ."""

    plan: str = "data"
    phase: str
    from_phase: str | None
    reason: str | None = None
    by: str
    number: int


class PhaseSummary(Stored):
    """What the phase left (``phase``, of ``plan``) did and leaves open at a change of phase:
    the words of who moved (``text``), the exit conditions not met (``open``), those carried to
    the handoff as limitations (``carried``: going forward only) and the counts of the phase."""

    plan: str = "data"
    phase: str
    text: str
    open: list[str]
    carried: list[str] = []
    counts: dict[str, Any]
    by: str
    number: int


class RaisedQuestion(Stored):
    """An open question a chart of the outcome raised, generated after looking: its ``form``
    (describe, predict, compare), the columns it names, the part of the rows the look read, and
    the look, the prediction and the findings it comes from in ``based_on``."""

    text: str
    form: str
    columns: list[str]
    part: str
    look: str
    prediction: str


KINDS: dict[str, type[Stored]] = {
    cls.__name__: cls
    for cls in (
        DatasetVersion,
        Column,
        Finding,
        Constraint,
        Seal,
        Look,
        Prediction,
        Lineup,
        LineupChoice,
        Evidence,
        Run,
        Limitation,
        NumberWarning,
        Document,
        DocumentExtract,
        ColumnMeaning,
        CleanVersion,
        Coverage,
        Verification,
        Feature,
        Pattern,
        Multiverse,
        TimingAnswer,
        PurposeView,
        ParamsChange,
        DataContext,
        PhaseEntered,
        PhaseSummary,
        RaisedQuestion,
    )
}
