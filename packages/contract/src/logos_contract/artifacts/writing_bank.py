"""The Writing Bank snapshot a writing run is written from (logos spec 11, WB-201 to WB-205).

Management takes the snapshot when the researcher confirms the journal and the research context,
from the bank release it holds. The writing stage reads only this artifact: it never calls the bank,
so a run is repeatable without the bank (WB-202), and a revision reuses its run's snapshot (WB-108).
Each entry keeps the bank's own ``status``, ``verification`` and ``sources`` (WB-203).
"""

from datetime import datetime
from typing import Any

from pydantic import Field, model_validator

from logos_contract.base import ContractModel

PLATFORM_WRITING_BANK_FRAME = "platform.writing_bank_frame/v1"

__all__ = [
    "FRAME_COLLECTIONS",
    "FRAME_OPTIONAL",
    "PLATFORM_WRITING_BANK_FRAME",
    "BankParity",
    "BankRelease",
    "DesignChoice",
    "CHOSEN_DESIGN",
    "FIXED_DESIGN",
    "PARITY_PASSED",
    "WritingBankFrame",
    "design_options",
    "parity_for",
]

#: The bank collections the stage computes from (WB-201): the plan (moves, frames, rules,
#: techniques, overclaims, words, styles), the method (standards, designs, threats, framing,
#: argument elements, declarations) and the strength of claims (claim types, evidence, modifiers,
#: strength levels, the matrix), with the venues and research contexts they name.
FRAME_COLLECTIONS = (
    "moves",
    "phrase-frames",
    "phrase-functions",
    "rules",
    "techniques",
    "overclaims",
    "lexical-sets",
    "vocabulary",
    "style-norms",
    "styles",
    "style-axes",
    "standards",
    "designs",
    "threats",
    "framing-types",
    "argument-elements",
    "declaration-types",
    "claim-types",
    "evidence-levels",
    "evidence-types",
    "evidence-modifiers",
    "strength-levels",
    "matrix",
    "journals",
    "paper-templates",
    "research-contributions",
    "section-types",
    "article-types",
    "macro-structures",
)


class BankRelease(ContractModel):
    release: str = Field(min_length=1)
    date: str
    content_hash: str = Field(alias="contentHash", min_length=1)
    #: The bank commit the Worker that served the snapshot was built from (WB-915).
    bank_commit: str = Field(alias="bankCommit", min_length=1)


class BankParity(ContractModel):
    """The parity cases this release and commit passed in logos's tests (WB-205)."""

    release: str
    bank_commit: str = Field(alias="bankCommit")
    cases: int = Field(ge=1)


#: The bank releases, each with the bank commit that served it, whose parity cases logos's
#: writing stage passes 100% (``stages/writing/tests/test_bank_parity.py``, which checks this list
#: against its fixture). A snapshot is taken only from one of them (WB-106, WB-205): 7920 strength
#: cases, 469 steps, 6 contexts and 190 check cases for each release.
PARITY_PASSED: tuple[BankParity, ...] = (
    BankParity(
        release="2026.11.11",
        bankCommit="8805c0e1ef76f6aa1081f956d1007a164d1ccb5d",
        cases=8585,
    ),
    BankParity(
        release="2026.11.12",
        bankCommit="f5bc0366178daca024d535f5dfc7e5035853f5c0",
        cases=8585,
    ),
    BankParity(
        release="2026.11.13",
        bankCommit="8efbf101749e9ef9f903add16035a8558da376f3",
        cases=8585,
    ),
    # the Worker's redeploy of the same release (hosting and per-account data only): its parity
    # cases, exported at this commit on 2026-12-17, are the cases above, case for case
    BankParity(
        release="2026.11.13",
        bankCommit="70451cdd923137bae3972cbb07ebad7404bfc99c",
        cases=8585,
    ),
)


#: The bank collections a snapshot takes when the bank serves them, and a snapshot made before
#: they were taken may lack: the stage reads each one where it is there and works without it.
#: ``metrics``: the bank's metric entries, which tell whether a prior study's result is on this
#: study's measure.
FRAME_OPTIONAL: tuple[str, ...] = ("metrics",)


def parity_for(release: str, bank_commit: str) -> BankParity | None:
    """The parity cases this release and bank commit passed, or None when they have none."""
    return next(
        (p for p in PARITY_PASSED if p.release == release and p.bank_commit == bank_commit),
        None,
    )


#: The ERP methods whose bank design is fixed (logos spec 11, WB-451, Q-B7, Q-B17). The evidence
#: type is read from the bank: the type whose ``designs`` name the design.
FIXED_DESIGN: dict[str, str] = {
    "offline_evaluation": "rd.benchmark-evaluation",
    "benchmark": "rd.benchmark-evaluation",
    "online_ab": "rd.controlled-experiment",
    "simulation": "rd.simulation-study",
}
#: The ERP methods a person matches to a bank design, from these (WB-451, WB-453): the record
#: does not say whether units were assigned at random, nor how an observational sample was drawn.
CHOSEN_DESIGN: dict[str, tuple[str, ...]] = {
    "observational_evaluation": (
        "rd.retrospective-records-study",
        "rd.cohort-study",
        "rd.cross-sectional-study",
    ),
    "controlled_experiment": (
        "rd.controlled-experiment",
        "rd.factorial-experiment",
        "rd.engineering-research",
    ),
}


def design_options(evidence_types: list[dict[str, Any]], method: str) -> list[dict[str, Any]]:
    """Every (design, evidence type) pair a person may choose for a method, read from the bank's
    evidence types; a design no evidence type names is offered with none."""
    out: list[dict[str, Any]] = []
    for design in CHOSEN_DESIGN.get(method, ()):
        types = [e["id"] for e in evidence_types if design in (e.get("designs") or [])]
        out += [{"design": design, "evidence_type": t} for t in types] or [
            {"design": design, "evidence_type": None}
        ]
    return out


class DesignChoice(ContractModel):
    """The researcher's match of one ERP method to a bank design, where the record does not fix
    it (WB-453): an observational sample, or a controlled experiment whose assignment the record
    does not state."""

    design: str = Field(min_length=1)
    #: Given when more than one evidence type of the bank names the design.
    evidence_type: str | None = None
    by: str = "researcher"


class WritingBankFrame(ContractModel):
    release: BankRelease
    journal_id: str = Field(min_length=1)
    context_id: str = Field(min_length=1)
    #: The venue and the research context in full, as the bank serves them.
    journal: dict[str, Any]
    context: dict[str, Any]
    #: The context's blueprint as the bank builds it: sections, steps, rules, word limits.
    blueprint: dict[str, Any]
    #: The kinds of convergence check, with their severity, as ``/logos/v1/checks`` lists them.
    checks: list[dict[str, Any]] = Field(default_factory=list)
    #: Every entry of each collection the stage computes from, by collection name.
    collections: dict[str, list[dict[str, Any]]]
    aliases: dict[str, str] = Field(default_factory=dict)
    parity: BankParity
    #: The researcher's design for each ERP method the table leaves open, by method (WB-453).
    designs: dict[str, DesignChoice] = Field(default_factory=dict)
    captured_at: datetime

    @model_validator(mode="after")
    def _whole(self) -> "WritingBankFrame":
        missing = [c for c in FRAME_COLLECTIONS if c not in self.collections]
        if missing:
            raise ValueError(f"the snapshot lacks collections the stage computes from: {missing}")
        if self.parity.release != self.release.release:
            raise ValueError("the parity cases belong to another release than the snapshot")
        if self.parity.bank_commit != self.release.bank_commit:
            raise ValueError(
                "the parity cases were exported from another bank commit than the one that "
                "served the snapshot"
            )
        if self.blueprint.get("inputs", {}).get("template") != self.context_id:
            raise ValueError("the blueprint is not the one of the chosen research context")
        return self
