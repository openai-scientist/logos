"""A check code makes on every program it builds from the hypothesis and the choices on record."""

from __future__ import annotations

from typing import Any

from logos_experiment_design.programs import fixed_variables


def constant_covariate_problems(hid: str, program: dict[str, Any]) -> list[str]:
    """A covariate that a population filter holds at one value adjusts for nothing, while the plan
    says the estimate is adjusted for it. The restriction itself conditions on the variable, so
    the covariate leaves the program and the adjustment set keeps the node."""
    constant = sorted(fixed_variables(program) & set(program.get("covariates") or []))
    return [
        f"{hid}: covariate {name} has one value after the population filter on {name}, so it "
        "adjusts for nothing. Remove it from the covariates: the filter already holds it fixed, "
        "and the adjustment set of a causal claim may keep it"
        for name in constant
    ]
