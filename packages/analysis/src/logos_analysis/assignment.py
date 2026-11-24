"""The rule for a random assignment of the exposure now lives in ``logos_analysis.rivals``, with
the rest of the rule for which rivals lower the claim kind."""

from logos_analysis.rivals import (
    ASSIGNMENT_RULES_OUT,
    assigned_at_random,
    closed_by_assignment,
    unclosed,
)

__all__ = ["ASSIGNMENT_RULES_OUT", "assigned_at_random", "closed_by_assignment", "unclosed"]
