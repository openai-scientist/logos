"""The wording of a finding about the groups of a sensitive column: a subgroup candidate on a
column the data stage marked as sensitive carries a fixed line, and the package flags it."""

from __future__ import annotations

FRAMING = (
    "an observed difference between groups, not a property of the group; "
    "it can come from structural causes"
)
FLAG = "sensitive_group"
