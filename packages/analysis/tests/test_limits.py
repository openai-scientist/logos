"""A limit of the data that a later record settles is not in the limits of a package."""

import pytest

from logos_analysis.limits import limits_in_force

SELF_REPORT = "self-reported answers (paid)"
NO_COVARIATE = "the question names no covariate"
UNDERPOWERED = "fewer than the rows one comparison of two equal groups needs"
FREE = "a limit with no record"
ALL_ADMINISTRATIVE = [{"columns": ["G3", "paid"], "measurement": "administrative"}]


def snapshot(confirmed: bool = True, groups: list[dict] | None = None) -> dict:
    mixed = [
        {"columns": ["G3"], "measurement": "administrative"},
        {"columns": ["paid"], "measurement": "self_report"},
    ]
    attributes = {
        "measurement": "self_report",
        "measurement_groups": mixed if groups is None else groups,
        "confirmed": confirmed,
    }
    return {
        "sources": [{"attributes": attributes}],
        "limit_records": [
            {
                "rule": "self_report",
                "kind": "measurement",
                "subject": "paid",
                "text": SELF_REPORT,
                "settled_by": "measurement",
            },
            {
                "rule": "positivity_no_covariate",
                "kind": "covariates",
                "subject": "paid/G3",
                "text": NO_COVARIATE,
                "settled_by": "plan.covariates",
            },
            {
                "rule": "underpowered",
                "kind": "allocation",
                "subject": "allocation",
                "text": UNDERPOWERED,
                "settled_by": "split.allocation",
            },
        ],
    }


def plan(outcome: str = "G3", covariates: list[str] | None = None) -> dict:
    program = {"exposure": ["paid"], "outcome": [outcome], "covariates": covariates or []}
    return {"hypotheses": [{"id": "H1", "program": program}]}


@pytest.mark.parametrize(
    ("snap", "the_plan", "kept", "gone"),
    [
        # controls: nothing is settled, so every limit stays
        (snapshot(), plan(), [SELF_REPORT, NO_COVARIATE, UNDERPOWERED, FREE], []),
        (
            snapshot(False, ALL_ADMINISTRATIVE),
            plan(),
            [SELF_REPORT, NO_COVARIATE, UNDERPOWERED, FREE],
            [],
        ),
        # covariates planned for another outcome settle nothing of this pair
        (snapshot(False), plan("G1", ["age"]), [SELF_REPORT, NO_COVARIATE, UNDERPOWERED, FREE], []),
        # a limit a later record settles is dropped; the allocation waits for its own record
        (
            snapshot(True, ALL_ADMINISTRATIVE),
            plan(),
            [NO_COVARIATE, UNDERPOWERED, FREE],
            [SELF_REPORT],
        ),
        (snapshot(), plan(covariates=["age"]), [SELF_REPORT, UNDERPOWERED, FREE], [NO_COVARIATE]),
    ],
)
def test_a_limit_settled_by_a_later_record_is_dropped_and_an_unsettled_one_stays(
    snap, the_plan, kept, gone
):
    found = [
        t
        for t, _ in limits_in_force(
            snap, the_plan, ["H1"], [SELF_REPORT, NO_COVARIATE, UNDERPOWERED, FREE]
        )
    ]
    assert all(text in found for text in kept)
    assert not any(text in found for text in gone)
    assert len(found) == len(kept) + (1 if gone == [NO_COVARIATE] else 0)  # a reworded limit stays


def allocation_snapshot(arms: list[int] | None) -> dict:
    record = {
        "rule": "underpowered",
        "kind": "allocation",
        "subject": "allocation",
        "text": UNDERPOWERED,
        "settled_by": "split.allocation",
    }
    return {"limit_records": [{**record, "arms": arms} if arms else record]}


def planned(power: float | None, needed: float | None = 0.8) -> dict:
    hypothesis = {
        "id": "H1",
        "decision_rule": {
            "mde_power": needed,
            "power_curve": {"alpha": 0.05, "points": [{"id": "p", "value": 1.0, "power": power}]}
            if power is not None
            else None,
        },
    }
    return {"hypotheses": [hypothesis]}


@pytest.mark.parametrize(
    ("arms", "power", "shown"),
    [
        ([39, 649], 0.375, ["39", "649", "0.375"]),  # the real arms and the realised power
        ([39, 649], None, [UNDERPOWERED]),  # control: no power record, unchanged
        (None, 0.375, [UNDERPOWERED]),  # control: no arms recorded, unchanged
        ([39, 649], 0.9, []),  # the power meets the plan's min_power: the limit drops
    ],
)
def test_the_allocation_limit_follows_the_real_arms_and_the_planned_power(arms, power, shown):
    found = limits_in_force(allocation_snapshot(arms), planned(power), ["H1"], [UNDERPOWERED])
    assert len(found) == (1 if shown else 0)
    for text, _ in found:
        assert all(word in text for word in shown)
        assert "equal" not in text or text == UNDERPOWERED


REQUIREMENT = "the analysis plan must follow a requirement recorded on Target"
REQUIREMENT_RECORD = {
    "rule": "plan_requirement",
    "kind": "plan_requirement",
    "subject": "Target",
    "text": REQUIREMENT,
    "settled_by": "plan.programs",
}
BINARIZED = {
    "exposure": ["grade"],
    "outcome": ["Target = Dropout"],
    "transforms": [
        {
            "kind": "binarize",
            "variables": ["Target"],
            "levels": ["Dropout"],
            "against": ["Graduate"],
        }
    ],
}


@pytest.mark.parametrize(
    ("programs", "stays"),
    [
        # control: a program reads the column as it is, so the requirement is not met
        ([BINARIZED, {"exposure": ["grade"], "outcome": ["Target"]}], True),
        # every program that reads the column places its levels
        ([BINARIZED], False),
        ([BINARIZED, {"exposure": ["grade"], "outcome": ["age"]}], False),
    ],
)
def test_a_requirement_on_a_column_stays_until_every_program_places_its_levels(programs, stays):
    the_plan = {"hypotheses": [{"id": f"H{i}", "program": p} for i, p in enumerate(programs)]}
    hids = [h["id"] for h in the_plan["hypotheses"]]
    found = limits_in_force({"limit_records": [REQUIREMENT_RECORD]}, the_plan, hids, [REQUIREMENT])
    assert (found[0][0] == REQUIREMENT) is stays
    assert len(found) == 1 and found[0][1]["settled_by"] == "plan.programs"
