"""The plans a paper's study or studies locked, each file as the lock left it.

The paper prints what the plans say, in tables and in words of its own, and the digest of each. A
reader who holds the paper to its plan needs the file the digest is of: Management takes it from
the research package, and the writing stage puts it in the submission package unchanged."""

import hashlib

from pydantic import Field

from logos_contract.base import ContractModel

PLATFORM_LOCKED_PLANS = "platform.locked_plans/v1"

__all__ = ["PLATFORM_LOCKED_PLANS", "LockedPlan", "LockedPlans"]


class LockedPlan(ContractModel):
    #: The study the plan is of, as the paper names it; "" for the paper of one study.
    study: str = ""
    #: The hypothesis the plan tests, as the paper names it.
    hypothesis: str
    #: The digest the research package gives the file, which its lock fixed.
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    #: The file, byte for byte in UTF-8.
    body: str

    def intact(self) -> bool:
        return hashlib.sha256(self.body.encode("utf-8")).hexdigest() == self.sha256


class LockedPlans(ContractModel):
    plans: list[LockedPlan] = Field(default_factory=list)
