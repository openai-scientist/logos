"""The evidence grade of each judged row, by a fixed rule over what the row rests on.

Every function here is pure. A row starts at four points; each weakness takes points away and
adds one reason, and a missing smallest effect of interest adds a reason without a deduction. Four
points are grade A, three B, two C and fewer D. A row that was not tested has no result to rest
on, so it is grade D.
"""

from __future__ import annotations

from collections.abc import Sequence

from logos_contract.artifacts import Grade, Hypothesis
from logos_contract.artifacts.execution import Flag
from logos_contract.artifacts.experiment_design import IndexedExperiment

_GRADES: dict[int, Grade] = {4: "A", 3: "B", 2: "C"}
NOT_TESTED: tuple[Grade, list[str]] = ("D", ["not tested: there is no result to grade"])


def grade(
    experiment: IndexedExperiment,
    hypothesis: Hypothesis | None,
    flags: Sequence[Flag],
    confirmatory: bool,
    agent_code: bool = False,
) -> tuple[Grade, list[str]]:
    """The grade of one row and the reasons for every point it lost. ``agent_code`` is true for a
    row computed by a coding agent's sealed code, which has no sensitivity variants."""
    points = 4
    reasons: list[str] = []
    if not confirmatory or experiment.role == "exploratory":
        points -= 1
        reasons.append("exploratory: not a confirmatory test")
    if hypothesis is not None and hypothesis.claim_type == "causal":
        missing = [name for name in hypothesis.confounders if name not in experiment.covariates]
        if not experiment.covariates or missing:
            points -= 2
            reason = "causal claim without adjustment"
            reasons.append(f"{reason}: {', '.join(missing)}" if missing else reason)
    if "not_robust" in flags:
        points -= 1
        reasons.append("not robust: the conclusion changes across sensitivity variants")
    if agent_code:
        points -= 1
        reasons.append("robustness not checked for agent code")
    if "bad_diagnostic" in flags:
        points -= 1
        reasons.append("a model diagnostic is bad")
    if hypothesis is not None and any(
        construct.fit == "proxy" and construct.variable in experiment.outcome
        for construct in hypothesis.constructs
    ):
        points -= 1
        reasons.append("the outcome is measured by a proxy")
    if "no_sesoi" in flags:
        reasons.append("no smallest effect of interest declared")
    return _GRADES.get(points, "D"), reasons
