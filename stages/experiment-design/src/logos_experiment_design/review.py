"""The independent review of the analysis plan: the Methodologist reads the plan as the hand-off
publishes it and code confirms each finding by its quote.

The review runs after the work step has ended, on a plan that is locked or waits for the
researcher's lock. A repair after that point would leave the design diagnosis and the lock stale
and no contract item would check them again, so a confirmed blocking finding is kept as a known
risk and published as a gap."""

from __future__ import annotations

from typing import Any

from logos_engine.harness import Workspace, object_guard

from logos_experiment_design.plan import assemble

OBJECT = "plan"
#: The most characters of the plan the reviewer is shown; the parts it judges come first.
MAX_CHARS = 60_000
DUTY = (
    "Check that each estimand matches its hypothesis statement (population, exposure contrast, "
    "outcome, summary measure); that the adjustment set of the causal diagram fits the "
    "confounders the plan states and adjusts for no collider or mediator; that the decision "
    "rule matches the SESOI (its metric, its direction, its source); that the family structure "
    "handles multiplicity for the primary and the secondary hypotheses; and that the power "
    "assumptions behind each label (exploratory or confirmatory) are stated."
)
_ORDER = (
    "hypotheses",
    "family_structure",
    "robustness",
    "external_validation",
    "design_diagnosis",
    "figure_slots",
)


def reviewed(ws: Workspace) -> dict[str, Any]:
    """The plan the hand-off publishes, without its ids and hashes."""
    built = assemble(ws).model_dump(mode="json")
    return {key: built[key] for key in _ORDER}


METHODOLOGIST = object_guard(
    "the Methodologist",
    {"estimand", "design", "multiplicity", "power", "decision_rule"},
    DUTY,
    reviewed,
    object_name=OBJECT,
    max_chars=MAX_CHARS,
)
