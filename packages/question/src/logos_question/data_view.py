"""What the question core reads of the data core, straight from the study record.

Nothing here is asked again of the researcher: a domain a person corrected, a role a person
confirmed and every look of the ledger come as the data core recorded them. What is missing is
said, so the ceiling can be lowered for it instead of guessed around.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from logos_data.objects import (
    Column,
    ColumnMeaning,
    DatasetVersion,
    Finding,
    Look,
    Pattern,
    Seal,
    TimingAnswer,
)
from logos_data.record import StudyRecord
from logos_dataset.context import AGENT, context_of
from logos_dataset.dictionary import confirmed_roles, roles_of
from logos_question.objects import Decision

#: The stop where the researcher gives the domain (``phases.DOMAIN``).
DOMAIN = "domain"
#: The stop where the researcher marks a column as an attribute nobody can change.
ATTRIBUTE = "attribute"
#: The stop where a person says the order of the rows was verified (a date, a documented sort).
ROW_ORDER = "row_order"
#: The decision that carries a finding of the data stage (``subject``: its pattern id) over to the
#: question stage, written when a handoff form that picked it is accepted. Once any is written,
#: the stage starts only from the findings carried over.
CARRY = "carry"

#: Words in a column's name or meaning that point to a sensitive attribute of a person, by kind
#: (the kinds of the data card's ``SensitiveMark``). English and Vietnamese, with or without marks.
SENSITIVE_WORDS: dict[str, re.Pattern[str]] = {
    kind: re.compile(rf"(?i)(?<![a-z]){words}", re.UNICODE)
    for kind, words in {
        "sex_gender": r"(gender|sex(?!t)|giới[ _]?tính|gioi[ _]?tinh)",
        "ethnicity_race": r"(ethnic|race(?![a-z])|racial|dân[ _]?tộc|dan[ _]?toc)",
        "income": r"(income|salary|wage|thu[ _]?nhập|thu[ _]?nhap|lương)",
        "health": r"(health|disease|diagnos|disab|cancer|tumou?r|malignan"
        r"|sức[ _]?khỏe|suc[ _]?khoe|bệnh|benh|chẩn[ _]?đoán|chan[ _]?doan"
        r"|ung[ _]?thư|ung[ _]?thu|khối[ _]?u|khoi[ _]?u|ác[ _]?tính|ac[ _]?tinh)",
        "religion": r"(religio|tôn[ _]?giáo|ton[ _]?giao)",
    }.items()
}


def sensitive_kind(*texts: str) -> str | None:
    """The kind of sensitive attribute ``texts`` (a column's name, its meaning) point to."""
    for kind, pattern in SENSITIVE_WORDS.items():
        if any(pattern.search(t) for t in texts if t):
            return kind
    return None


@dataclass(frozen=True)
class Issue:
    """A finding of the data stage's checks that a question built on the data must carry."""

    id: str
    kind: str
    check: str
    columns: tuple[str, ...]
    counts: dict


#: Finding kinds that are suggestions to the data stage, not problems of the data.
NOT_ISSUES = ("skipped",)
SUGGESTION = "_candidate"


def issues_of(record: StudyRecord) -> tuple[tuple[Issue, ...], frozenset[str]]:
    """The data stage's current findings, none rejected, and the checks it skipped."""
    findings = list(record.items(Finding))
    replaced = {b for f in findings for b in f.based_on}  # type: ignore[attr-defined]
    current = [f for f in findings if f.id not in replaced and f.source != "rejected"]  # type: ignore[attr-defined]
    skipped = frozenset(f.check for f in current if f.kind == "skipped")  # type: ignore[attr-defined]
    issues = tuple(
        Issue(f.id, f.kind, f.check, tuple(f.columns), dict(f.counts))  # type: ignore[attr-defined]
        for f in current
        if f.kind not in NOT_ISSUES and not f.kind.endswith(SUGGESTION)  # type: ignore[attr-defined]
    )
    return issues, skipped


@dataclass(frozen=True)
class CandidateQuestion:
    """An open question a pattern of the exploration raised: generated after looking."""

    text: str
    pattern: str
    columns: tuple[str, ...]
    looks: int


@dataclass(frozen=True)
class DataView:
    """The data a question can stand on. ``domain_known``: a person corrected the context, or the
    agent settled it (``certainty`` ``settled``); an uncertain domain only the agent read is not
    known, so the stage asks the researcher before any question that needs its meaning."""

    version: str | None
    columns: frozenset[str]
    roles: dict[str, str]
    confirmed: dict[str, str]
    domain: str | None
    certainty: str | None
    domain_by_person: bool
    looks: tuple[Look, ...] = ()
    candidates: tuple[CandidateQuestion, ...] = field(default=())
    #: The level the data stage's clean version reaches (exploration, analysis, confirmation),
    #: None while it has no clean version: the platform reads it from the data stage's handoff.
    readiness: str | None = None
    #: The researcher's latest answer per column to "is it known before the outcome?".
    known_before: dict[str, bool] = field(default_factory=dict)
    #: The distinct values the data stage counted per column (none for the outcome before the seal).
    distinct: dict[str, int] = field(default_factory=dict)
    #: The rows of the data, and those set aside unseen for confirmation; None with no seal.
    rows: int | None = None
    confirmation_rows: int | None = None
    #: The columns the researcher marked as attributes nobody can change (sex, ethnicity, age).
    attributes: frozenset[str] = frozenset()
    #: What the data stage's checks found, and the checks it skipped (by check name).
    issues: tuple[Issue, ...] = ()
    skipped: frozenset[str] = frozenset()
    order_verified: bool = False
    #: The columns that may hold a sensitive attribute of a person (column -> kind), read by code
    #: from each column's name and meaning, so the researcher is not asked about the data again.
    sensitive: dict[str, str] = field(default_factory=dict)

    @property
    def domain_known(self) -> bool:
        return self.domain is not None and (self.domain_by_person or self.certainty == "settled")

    def looks_of(self, columns: set[str]) -> list[str]:
        """The looks of the ledger that read any of ``columns``, by id."""
        return [look.id for look in self.looks if columns & set(look.columns)]


def read(record: StudyRecord, readiness: str | None = None) -> DataView:
    """The data view of the latest data version of ``record``. A domain the researcher gave at
    this stage's own stop (``Decision`` ``domain``, known) stands as a domain a person confirmed:
    the data stage is not asked again."""
    versions = list(record.items(DatasetVersion))
    version = versions[-1].id if versions else None
    names = frozenset(
        c.name  # type: ignore[attr-defined]
        for c in record.items(Column)
        if version is not None and version in c.based_on
    )
    context = context_of(record)
    candidates = tuple(
        CandidateQuestion(p.question, p.id, tuple(p.columns), p.looks)  # type: ignore[attr-defined]
        for p in record.items(Pattern)
        if p.question  # type: ignore[attr-defined]
    )
    carried = {d.subject for d in record.items(Decision) if d.stop == CARRY}  # type: ignore[attr-defined]
    if carried:
        candidates = tuple(c for c in candidates if c.pattern in carried)
    given = [
        d
        for d in record.items(Decision)
        if d.stop == DOMAIN and d.known and d.choice.strip()  # type: ignore[attr-defined]
    ]
    domain = context.domain if context else None
    by_person = bool(context) and not context.by.startswith(AGENT)  # type: ignore[union-attr]
    if given:
        domain, by_person = given[-1].choice, True  # type: ignore[attr-defined]
    columns = [
        c
        for c in record.items(Column)
        if version is not None and version in c.based_on  # type: ignore[attr-defined]
    ]
    seals = list(record.items(Seal))
    seal = seals[-1] if seals else None
    confirm = (
        seal.confirmation_rows  # type: ignore[attr-defined]
        if seal is not None and seal.label == "confirmatory"  # type: ignore[attr-defined]
        else (0 if seal is not None else None)
    )
    issues, skipped = issues_of(record)
    meanings = {m.column: m.meaning for m in record.items(ColumnMeaning)}  # type: ignore[attr-defined]
    sensitive = {
        name: kind
        for name in sorted(names)
        if (kind := sensitive_kind(name, meanings.get(name, ""))) is not None
    }
    return DataView(
        issues=issues,
        sensitive=sensitive,
        order_verified=any(
            d.stop == ROW_ORDER and d.known  # type: ignore[attr-defined]
            for d in record.items(Decision)
        ),
        skipped=skipped,
        version=version,
        columns=names,
        roles=roles_of(record, version) if version else {},
        confirmed=confirmed_roles(record, version) if version else {},
        domain=domain,
        certainty=context.certainty if context else None,
        domain_by_person=by_person,
        looks=tuple(record.items(Look)),  # type: ignore[arg-type]
        candidates=candidates,
        readiness=readiness,
        known_before={
            a.column: a.known_before  # type: ignore[attr-defined]
            for a in record.items(TimingAnswer)
        },
        distinct={c.name: c.distinct for c in columns if c.distinct is not None},  # type: ignore[attr-defined]
        rows=seal.rows if seal is not None else None,  # type: ignore[attr-defined]
        confirmation_rows=confirm,
        attributes=frozenset(
            d.subject  # type: ignore[attr-defined]
            for d in record.items(Decision)
            if d.stop == ATTRIBUTE and d.known  # type: ignore[attr-defined]
        ),
    )
