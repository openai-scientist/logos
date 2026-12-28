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
        # a flipped sign, and a scale the sentence does not name
        ("$57.91 more", False),
        ("The price fell by $57.91", True),
        ("Giá thấp hơn 57,91", True),
        ("1.11 stones in ten", False),
        ("15000 sales", False),
        ("1500 sales", False),
        ("1500 thousand sales", True),
        ("1.5 sales", False),
    ],
)
def test_a_number_said_another_way_is_still_the_records(said, held, monkeypatch):
    async def given(*_args):
        return [{"estimate": -57.909, "share": 0.0111, "total": 1500000}]

    async def nothing(*_args):
        return []

    monkeypatch.setattr(show, "_given_by", given)
    monkeypatch.setattr(show, "_shown", nothing)
    monkeypatch.setattr(show, "_persons", nothing)
    evidence = {"says": said, "ref": "run-1", "source": "the comparison"}
    problem = asyncio.run(show.evidence_problem(None, None, evidence))
    assert (problem is None) is held, problem


def test_a_true_number_kept_elsewhere_is_found_and_its_record_named(monkeypatch):
    """29 of 30 reasons refused in live studies said a true number under another reference."""

    async def given(_app, _workspace, ref):
        return [{"yes": 320, "no": 130}] if ref == "run-9" else []

    async def shown(*_args):
        # the assistant gave 7777 to the tool itself: read back, it proves nothing
        return [(['{"yes": 320, "no": 130, "limit": 7777}'], {"limit": 7777}, ["run-9", "x"])]

    async def persons(*_args):
        return ["filming costs $250 per stone"]

    for name, made in (("_given_by", given), ("_shown", shown), ("_persons", persons)):
        monkeypatch.setattr(show, name, made)

    def check(says, ref):
        evidence = {"says": says, "ref": ref, "source": "s"}
        problem = asyncio.run(show.evidence_problem(None, None, evidence))
        (named,) = asyncio.run(show.named(None, None, [evidence]))
        return problem, named["ref"]

    assert check("320 yes and 130 no, 450 in all", "table-1") == (None, "run-9")
    assert check("320 said yes", "") == (None, "run-9")
    assert check("you pay $250 per stone", "table-1") == (None, "table-1")
    for says in ("321 said yes", "at most 7777 rows"):
        for ref in ("table-1", ""):
            problem, kept = check(says, ref)
            assert problem and kept == ref


def test_a_picture_says_which_version_of_the_data_its_run_read():
    clean = {"command": "python3 -c \"pd.read_csv('clean_exploration.csv')\""}
    assert show.table_read([clean]) == "your table after the approved changes"
    raw = {"command": "python3 -c \"pd.read_csv('exploration.csv')\""}
    assert show.table_read([raw]) == "your file as uploaded, before any change"
    assert show.table_read([]) == ""
