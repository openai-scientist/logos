"""The numbers a person is shown are the record's: most live refusals were of numbers it held."""

import asyncio

import pytest

from management.workspace import show


@pytest.mark.parametrize(
    ("said", "held"),
    [
        ("$57.91 less, with a 95% range", True),
        ("1.1 percentage points higher", True),
        ("98.9% did not", True),
        ("1.5 million in all", True),
        ("97.9% did not", False),
        ("$58.40 less", False),
        ("12.6 percentage points higher", False),
    ],
)
def test_a_number_said_another_way_is_still_the_records(said, held, monkeypatch):
    async def given(*_args):
        return [{"estimate": -57.909, "share": 0.0111, "total": 1500000}]

    monkeypatch.setattr(show, "_given_by", given)
    evidence = {"says": said, "ref": "run-1", "source": "the comparison"}
    problem = asyncio.run(show.evidence_problem(None, None, evidence))
    assert (problem is None) is held, problem
