"""The verdict and flag words of an execution result."""

from typing import Literal

from logos_contract.base import EXECUTION_RESULTS

__all__ = [
    "EXECUTION_RESULTS",
    "Flag",
    "Verdict",
]

Verdict = Literal["supported", "trivial", "not_supported", "insufficient", "not_tested"]
Flag = Literal[
    "not_robust",
    "bad_diagnostic",
    "no_sesoi",
    "fallback_used",
    "negative_control_associated",
    "permutation_disagrees",
    "adjustment_dependent",
    "adjustment_flips",
]
