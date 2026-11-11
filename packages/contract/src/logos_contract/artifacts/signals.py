"""The signal ledger: one record of each thing a stage found that the researcher or a later stage
may need to act on. Every stage writes its signals with a kind from ``SignalKind``; the stage's
artifact carries the list in its metadata under ``signals``."""

import hashlib
from enum import StrEnum
from typing import Self

from pydantic import Field, model_validator

from logos_contract.base import ContractModel

__all__ = [
    "BLIND_END_ACCEPTED_PARAM",
    "SIGNALS_FILE",
    "HandledBy",
    "InfoTier",
    "Signal",
    "SignalKind",
    "SignalRefs",
    "SignalSeverity",
    "SignalStatus",
    "signal_id",
]

#: The step output that holds a run's signals as a JSON list.
SIGNALS_FILE = "signals.json"

#: The run parameter that carries the reason the student gave for accepting a run that ends before
#: the results are opened; the stage reads it and then ends with the descriptive results.
BLIND_END_ACCEPTED_PARAM = "blind_end_accepted"

#: The run parameter that carries the confirmations an earlier dataset run of the same project
#: recorded on the same file (``Confirmation`` dumps); the stage reuses those whose file matches.
PRIOR_CONFIRMATIONS_PARAM = "prior_confirmations"


class SignalKind(StrEnum):
    dataset_fitness = "dataset_fitness"
    timing_unconfirmed = "timing_unconfirmed"
    timing_disagreement = "timing_disagreement"
    collinear_covariates = "collinear_covariates"
    uninformative_plan = "uninformative_plan"
    model_form = "model_form"
    split_lost = "split_lost"
    beyond_registered_branch = "beyond_registered_branch"
    inconclusive = "inconclusive"
    adjustment_dependent = "adjustment_dependent"
    negative_control_associated = "negative_control_associated"
    replicate = "replicate"
    #: A contract item the stage left unmet: its agent said its tools cannot repair it, or the
    #: stage ended without an input the next stage needs.
    stage_gap = "stage_gap"


class SignalSeverity(StrEnum):
    info = "info"
    major = "major"
    blocking = "blocking"


class SignalStatus(StrEnum):
    open = "open"
    handled = "handled"
    accepted = "accepted"
    assumed = "assumed"


class InfoTier(StrEnum):
    i0 = "I0"
    i1 = "I1"
    i2 = "I2"
    i3 = "I3"
    i4 = "I4"
    i5 = "I5"
    l1_1b = "L1-1b"


class SignalRefs(ContractModel):
    """What a signal is about: an object of the stage, columns, hypotheses."""

    object: str | None = None
    columns: list[str] = Field(default_factory=list)
    hypotheses: list[str] = Field(default_factory=list)


class HandledBy(ContractModel):
    """The loop and round that handled a signal."""

    loop: str
    round: int = Field(ge=1)


def signal_id(kind: SignalKind, stage: str, refs: SignalRefs) -> str:
    """The id of a signal: the same kind, stage and refs always give the same id."""
    key = "|".join(
        [kind.value, stage, refs.object or "", ",".join(refs.columns), ",".join(refs.hypotheses)]
    )
    return "sig-" + hashlib.sha256(key.encode()).hexdigest()[:12]


class Signal(ContractModel):
    id: str = ""
    kind: SignalKind
    layer: str
    severity: SignalSeverity
    stage: str
    refs: SignalRefs = Field(default_factory=SignalRefs)
    info_tier: InfoTier
    status: SignalStatus = SignalStatus.open
    handled_by: HandledBy | None = None
    #: The researcher's own words, required when the status is ``accepted``.
    reason: str = ""
    #: What the stage found, for the reader of the ledger.
    detail: str = ""

    @model_validator(mode="after")
    def _fill(self) -> Self:
        if not self.id:
            self.id = signal_id(self.kind, self.stage, self.refs)
        if self.status is SignalStatus.accepted and not self.reason.strip():
            raise ValueError("an accepted signal carries the researcher's reason")
        return self
