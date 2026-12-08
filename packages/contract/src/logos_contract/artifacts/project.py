"""The project views: what the Platform tells a stage about the earlier work of its project.

The Platform writes one frozen copy at the start of a stage run, from the append-only project
record, and the stage reads it through the read-only tools ``project_brief`` and
``project_records``. A view holds ids, counts, statuses and words. It never holds an estimate, an
interval or a p value, and it holds a verdict word or a grade only for a record made on another
dataset snapshot than the one of the viewing run."""

from typing import Any, Literal

from pydantic import Field, model_validator

from logos_contract.base import PROJECT_VIEWS, ContractModel
from logos_contract.handoff_decisions import Decision, LedgerEntry

__all__ = [
    "ANSWER_KEPT",
    "CARRIED",
    "PROJECT_VIEWS",
    "ClaimView",
    "ClaimVerdict",
    "EarlierAnswer",
    "KeptAnswer",
    "ObjectPin",
    "PARTITION_SPENT",
    "PartitionPart",
    "PartitionState",
    "PartitionView",
    "ProjectRecordView",
    "ProjectRequest",
    "ProjectViews",
    "REQUEST_RAISED",
    "REQUEST_SETTLED",
    "RequestSettlement",
    "RivalView",
    "SettledPremise",
    "TriedCount",
    "carried_from",
    "carried_ref",
]

RecordKind = Literal[
    "stage_outcome",
    "test",
    "decision",
    "answer",
    "assumption",
    "finding",
    "note",
    "proposal",
    "rival",
    "object",
    "request",
    "partition",
]
#: The parts of a dataset file's rows, and the two states a part of the ledger moves through: it is
#: ``sealed`` when a confirmatory seal fixes it, ``unsealed`` once the results held for it were
#: opened and the rows are no longer unseen.
PartitionPart = Literal["exploration", "confirmation", "reserve"]
PartitionState = Literal["sealed", "unsealed"]
#: The machine-readable cause of the refusal of a confirmatory seal on a part that is not unseen.
PARTITION_SPENT = "partition_spent"
#: Where a request goes: the researcher, or the scope of a stage.
RequestTarget = Literal["researcher", "dataset", "hypothesis", "experiment_design", "execution"]
RequestKind = Literal["question", "reopen", "revisit", "change_design", "other"]
RequestState = Literal["open", "answered", "declined", "superseded"]
ClaimStatus = Literal["contested", "supported", "not_supported", "unresolved"]


class ObjectPin(ContractModel):
    """An artifact pinned by its id and its hash."""

    artifact_id: str
    schema_id: str
    sha256: str = Field(pattern=r"^[a-fA-F0-9]{64}$")


#: The last part of the activity event ``<engine_key>.request_raised`` a stage sends when it asks
#: the researcher or another scope for something (``ProjectRequest``).
REQUEST_RAISED = "request_raised"


class ProjectRequest(ContractModel):
    """What a stage asks of the researcher or of another scope. The Platform records it with the
    scope of the stage that sent it; it schedules nothing from it."""

    to: RequestTarget
    kind: RequestKind
    reasons: list[str] = Field(min_length=1)
    evidence_refs: list[str] = Field(default_factory=list)


#: The last part of the activity event ``<engine_key>.request_settled`` a stage sends when it has
#: dealt with a request raised to it, or declines it (``RequestSettlement``).
REQUEST_SETTLED = "request_settled"


class RequestSettlement(ContractModel):
    """What the stage a request was raised to did with it: ``answered`` (it acted on the request or
    answers it) or ``declined``, always with its reason. The Platform replaces the open request
    with a record in that state; it schedules nothing from it."""

    request_id: str
    state: Literal["answered", "declined"]
    reason: str = Field(min_length=12)


class ProjectRecordView(ContractModel):
    """One record as a stage may see it."""

    record_id: str
    kind: RecordKind
    run_id: str
    stage_run_id: str | None = None
    stage_key: str | None = None
    claim_key: str | None = None
    claim_scope: str | None = None
    hypothesis_ids: list[str] = Field(default_factory=list)
    #: The dataset snapshot and the rows (the split digest) the record was made on.
    snapshot_sha256: str | None = None
    rows: str | None = None
    recorded_at: str
    #: Who wrote it: ``code``, ``researcher`` or ``model``.
    source: Literal["code", "researcher", "model"] = "code"
    status: str | None = None
    #: What kind of test a ``test`` record is: ``confirmatory``, ``validation``,
    #: ``subgroup_scan`` and so on.
    test_kind: str | None = None
    subgroups: list[str] = Field(default_factory=list)
    count: int | None = Field(default=None, ge=0)
    gaps: list[str] = Field(default_factory=list)
    #: A dead end, an answer, an assumption or a note, in words.
    text: str | None = None
    #: Set only when the record was made on another snapshot than the viewing run's.
    verdict: str | None = None
    grade: str | None = None
    #: What an ``answer`` is about (``timing``, ``margin``) or the kind of a ``rival``
    #: (``confounder``, ``selection`` ...).
    topic: str | None = None
    #: The column an answer is about, or the ``exposure|outcome`` pair of a margin.
    column: str | None = None
    #: The researcher's word for the column (``before``, ``changed``, ``unknown``), or the margin
    #: they typed.
    word: str | None = None
    #: The columns a rival names.
    columns: list[str] = Field(default_factory=list)
    #: An ``object`` record: the published artifact (its schema id, id and sha256) and the pins it
    #: was built on.
    schema_id: str | None = None
    artifact_id: str | None = None
    sha256: str | None = None
    pins: list[ObjectPin] = Field(default_factory=list)
    #: A ``request`` record: who asked (``from_scope``), whom (``to``), what kind of request, why,
    #: what it rests on (record or artifact ids) and where it stands.
    from_scope: str | None = None
    to: RequestTarget | None = None
    request_kind: RequestKind | None = None
    reasons: list[str] = Field(default_factory=list)
    evidence_refs: list[str] = Field(default_factory=list)
    request_state: RequestState | None = None


#: The last part of the activity event ``<engine_key>.answer_kept`` a stage sends when the
#: researcher's answer at one of its questions settles one thing (``KeptAnswer``).
ANSWER_KEPT = "answer_kept"


class KeptAnswer(ContractModel):
    """What one answer of the researcher settled, as the stage that asked reads it: the kind of
    question (``topic``), what it was about (``column``: a column, a pair ``exposure|outcome``, or
    the name of the role it fills), the word or value given, and the question as it was put. The
    Platform keeps it as the researcher's answer from the moment it is given."""

    topic: str = Field(min_length=1)
    column: str = Field(min_length=1)
    word: str = Field(min_length=1)
    question: str | None = None


class EarlierAnswer(ContractModel):
    """An answer the researcher gave earlier on the same dataset file, in an earlier run or in an
    earlier stage run of the same run, offered back as their answer. A stage uses it only for the
    same question on the same file, and says that it did; the researcher can still change it."""

    topic: str
    column: str
    word: str
    run_id: str
    record_id: str
    claim_key: str | None = None
    #: The question the answer replied to, as its gate put it: a timing answer is about the
    #: exposure that question names.
    question: str | None = None
    #: The other words the researcher gave for the same column in earlier runs, oldest first:
    #: not empty when the answer changed between runs.
    earlier_words: list[str] = Field(default_factory=list)


#: The start of the evidence ref of a record the researcher settled in an earlier run and the
#: Platform carried into this one: ``carried:<run id>:<project record id>``.
CARRIED = "carried:"


def carried_ref(run_id: str, record_id: str) -> str:
    return f"{CARRIED}{run_id}:{record_id}"


def carried_from(record: Decision) -> str | None:
    """The run a carried record was settled in; None for a record written in this run."""
    ref = next((r for r in record.evidence_refs if r.startswith(CARRIED)), None)
    return ref.removeprefix(CARRIED).split(":", 1)[0] if ref else None


class SettledPremise(ContractModel):
    """A premise the researcher settled on this run's dataset file in an earlier run of the
    project: what a column means, its unit or its measure, facts of the file; or when a column was
    recorded relative to an ``exposure``, which holds only for that exposure. ``record`` is their
    decision as a stage takes it into its records: confirmed, by the researcher, citing
    ``carried_ref(run_id, record_id)``. A stage does not ask it again where it holds; a new answer
    of the researcher supersedes it."""

    record: Decision
    run_id: str
    #: The project record that holds it.
    record_id: str
    #: The question it answered, as its gate put it, when the Platform knows it.
    question: str | None = None
    settled_at: str
    #: The exposure columns an order (``column_time``) was settled against: it holds for a
    #: hypothesis with this exposure, and for another it is only the researcher's earlier word.
    #: Empty for a fact of the file (meaning, unit, measure).
    exposure: list[str] = Field(default_factory=list, exclude_if=lambda value: not value)


class RivalView(ContractModel):
    """A rival explanation an accepted plan of an earlier run named, and whether that plan
    handled it. A label and a lead: never a reason to drop or keep a hypothesis."""

    claim_key: str | None = None
    #: The ``exposure|outcome`` columns of the hypothesis the rival stands against: a claim key
    #: follows a model's words and changes between runs, the columns do not.
    pair: str | None = None
    topic: str
    statement: str
    columns: list[str] = Field(default_factory=list)
    #: ``open`` when no accepted plan handled it, ``handled`` when the newest one did.
    status: Literal["open", "handled"]
    run_ids: list[str] = Field(default_factory=list)


class ClaimVerdict(ContractModel):
    run_id: str
    verdict: str
    grade: str | None = None


class ClaimView(ContractModel):
    """One claim key and scope with every test of it in the project."""

    claim_key: str
    claim_scope: str | None = None
    status: ClaimStatus
    tests: int = Field(ge=0)
    run_ids: list[str] = Field(default_factory=list)
    hypothesis_ids: list[str] = Field(default_factory=list)
    #: The verdicts of records made on other snapshots; empty when every test used this one.
    verdicts: list[ClaimVerdict] = Field(default_factory=list)


class PartitionView(ContractModel):
    """One part of the rows of the viewing run's dataset file, as the partition ledger holds it:
    ``(snapshot_sha256, rows, part)`` and its state. ``run_ids`` are the runs of the viewing
    project that unsealed it; ``count`` is every run, of any project, that did."""

    snapshot_sha256: str
    #: The split mask digest of the rows the part belongs to.
    rows: str
    part: PartitionPart
    state: PartitionState
    run_ids: list[str] = Field(default_factory=list)
    count: int = Field(default=0, ge=0)


class TriedCount(ContractModel):
    """How many times a procedure was tried on the same snapshot and rows: the project tried
    ledger. A stage reads it to raise the bar for a candidate."""

    snapshot_sha256: str
    rows: str | None = None
    procedure: str
    #: The tests tried: a screen of 46 pairs counts 46, a scan for subgroups counts 1.
    count: int = Field(ge=1)
    #: The procedures run: each screen or scan counts 1, however many tests it held, and a
    #: deterministic repeat of one counts once. A ledger without it counts a procedure per test.
    procedures: int = Field(ge=1)
    run_ids: list[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _procedures_default_to_the_tests(cls, data: Any) -> Any:
        if isinstance(data, dict) and "procedures" not in data and "count" in data:
            return {**data, "procedures": data["count"]}
        return data


class ProjectViews(ContractModel):
    schema_id: Literal["platform.project_views/v1"] = Field(PROJECT_VIEWS, alias="schema")
    run_id: str
    #: The snapshot of the viewing run; None while the run has none. Without it no verdict word
    #: or grade is shown.
    snapshot_sha256: str | None = None
    brief: str = ""
    #: How many items the brief cut to stay under its cap; the tool ``project_records`` has them.
    brief_cut: int = Field(default=0, ge=0)
    claims: list[ClaimView] = Field(default_factory=list)
    tried: list[TriedCount] = Field(default_factory=list)
    open_work: list[str] = Field(default_factory=list)
    lessons: list[str] = Field(default_factory=list)
    records: list[ProjectRecordView] = Field(default_factory=list)
    #: The researcher's newest answer per topic and column in earlier runs on this run's dataset
    #: file; empty while the run has no file.
    earlier_answers: list[EarlierAnswer] = Field(default_factory=list)
    #: The rivals earlier accepted plans named, on any file.
    rivals: list[RivalView] = Field(default_factory=list)
    #: The premises the same researcher settled on this run's dataset file in other runs of the
    #: project, the newest per kind and subject; empty while the run has no file.
    premises: list[SettledPremise] = Field(default_factory=list, exclude_if=lambda value: not value)
    #: The ledger entries the agent of the viewing stage wrote in earlier tries of the same stage
    #: in this run (its forks and rival judgements), each with its ``iteration`` and the
    #: ``sent_back`` finding that ended that try. Never an entry that rests on a confirmatory
    #: result. A stage reads them as context: it keeps, revises or drops each.
    earlier_entries: list[LedgerEntry] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    #: The open requests addressed to the viewing scope (or to every scope that reads them).
    requests: list[ProjectRecordView] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    #: The ledger of the parts of this run's dataset file that a lock fixed or an unseal opened,
    #: in any project; empty while no part has been sealed.
    partitions: list[PartitionView] = Field(
        default_factory=list, exclude_if=lambda value: not value
    )
    #: Why the views are incomplete, for example when building them failed.
    gaps: list[str] = Field(default_factory=list)
