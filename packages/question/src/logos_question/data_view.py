"""What the question core reads of the data core, straight from the study record.

Nothing here is asked again of the researcher: a domain a person corrected, a role a person
confirmed and every look of the ledger come as the data core recorded them. What is missing is
said, so the ceiling can be lowered for it instead of guessed around.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from logos_data.context import AGENT, context_of
from logos_data.dictionary import confirmed_roles, roles_of
from logos_data.objects import Column, DatasetVersion, Look, Pattern
from logos_data.record import StudyRecord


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

    @property
    def domain_known(self) -> bool:
        return self.domain is not None and (self.domain_by_person or self.certainty == "settled")

    def looks_of(self, columns: set[str]) -> list[str]:
        """The looks of the ledger that read any of ``columns``, by id."""
        return [look.id for look in self.looks if columns & set(look.columns)]


def read(record: StudyRecord) -> DataView:
    """The data view of the latest data version of ``record``."""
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
    return DataView(
        version=version,
        columns=names,
        roles=roles_of(record, version) if version else {},
        confirmed=confirmed_roles(record, version) if version else {},
        domain=context.domain if context else None,
        certainty=context.certainty if context else None,
        domain_by_person=bool(context) and not context.by.startswith(AGENT),  # type: ignore[union-attr]
        looks=tuple(record.items(Look)),  # type: ignore[arg-type]
        candidates=candidates,
    )
