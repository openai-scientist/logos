"""The role of a third column derived from its stated parts, by the definitions."""

from __future__ import annotations

import pytest

from logos_contract.handoff_decisions import RoleParts, role_of

Y, N, T = "yes", "no", "cannot_tell"

#: (exposure changes it, outcome changes it, it changes the exposure, it changes the outcome,
#: when it is fixed) -> the role.
ROLES = [
    ((N, N, Y, Y, "before"), "common_cause"),
    ((N, N, Y, Y, T), "common_cause"),
    ((Y, N, N, Y, "after"), "mediator"),
    ((Y, Y, N, N, "after"), "collider"),
    ((Y, Y, N, N, T), "collider"),
    ((N, N, N, Y, "before"), "not_a_cause"),
    ((Y, N, N, N, "after"), "not_a_cause"),
    # the time settles a part left open: fixed before, neither end can change it
    ((T, T, Y, Y, "before"), "common_cause"),
    # a part left open that changes the role leaves the role open
    ((T, N, Y, Y, T), "cannot_tell"),
    ((Y, T, N, Y, "after"), "cannot_tell"),
    # parts that contradict the time leave it open
    ((Y, Y, N, N, "before"), "cannot_tell"),
    ((N, N, Y, Y, "after"), "cannot_tell"),
]


def parts(answers: tuple[str, ...]) -> RoleParts:
    keys = (
        "exposure_changes_it",
        "outcome_changes_it",
        "it_changes_exposure",
        "it_changes_outcome",
        "fixed",
    )
    return RoleParts.model_validate(
        {key: {"answer": a, "sentence": "stated"} for key, a in zip(keys, answers, strict=True)}
    )


@pytest.mark.parametrize(("answers", "role"), ROLES)
def test_the_role_is_derived_from_its_parts(answers, role):
    assert role_of(parts(answers)) == role
