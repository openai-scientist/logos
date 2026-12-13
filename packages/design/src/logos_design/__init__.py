"""The experiment design core (ED): the Protocol, the ED standard as data, the fill by the
standard, the claim ceiling, precision and decision rules. Pure and deterministic: no model is
called here, so the same inputs and decisions always give the same Protocol."""

from pathlib import Path

from logos_design.fill import Aggregates, Filled, fill
from logos_design.lifecycle import differences, holds_sealed, lock_hash, submit_problems
from logos_design.model import (
    DataFacts,
    Decisions,
    Deviation,
    Protocol,
    QuestionFacts,
)
from logos_design.problems import DesignError, Problem
from logos_design.standard import CURRENT, load

#: The Skills the agents of a design Workspace read (seeded into the Skill Registry).
SKILLS = Path(__file__).parent / "skills"

__all__ = [
    "CURRENT",
    "SKILLS",
    "Aggregates",
    "DataFacts",
    "Decisions",
    "DesignError",
    "Deviation",
    "Filled",
    "Problem",
    "Protocol",
    "QuestionFacts",
    "differences",
    "fill",
    "holds_sealed",
    "load",
    "lock_hash",
    "submit_problems",
]
