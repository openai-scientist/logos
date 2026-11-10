"""The conformance script: the unproved count and the check of named proofs on a small workspace."""

from pathlib import Path
from typing import NamedTuple

import pytest

import conformance


class Req(NamedTuple):
    status: str
    proof: str = ""


@pytest.fixture
def workspace(tmp_path: Path) -> Path:
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "lanes.toml").write_text(
        '[projects.lib]\ndir = "libs/lib"\n', encoding="utf-8"
    )
    tests = tmp_path / "libs" / "lib" / "tests"
    tests.mkdir(parents=True)
    (tests / "test_real.py").write_text("def test_it_holds():\n    assert True\n", encoding="utf-8")
    return tmp_path


def test_only_check_rows_without_a_proof_count_as_unproved():
    rows = [Req("check"), Req("check", "a.py::test_x"), Req("guidance"), Req("missing")]
    assert conformance.unproved(rows) == 1


class FullReq(NamedTuple):
    text: str
    level: str
    status: str
    detail: str = ""
    proof: str = ""


class Card(NamedTuple):
    step: str
    requirements: tuple


def _section(lines: list[str], title: str) -> list[str]:
    start = lines.index(title) + 1
    end = start
    while end < len(lines) and lines[end] != "":
        end += 1
    return lines[start:end]


def test_method_report_lists_each_section_and_leaves_out_the_rest():
    cards = {
        "s": [
            Card(
                "step",
                (
                    FullReq("bare must", "must", "check"),
                    FullReq("proved must", "must", "check", proof="a.py::t"),
                    FullReq("bare should", "should", "check"),
                    FullReq("odd must", "must", "different", "we use X"),
                    FullReq("gone must", "must", "missing", "no source"),
                    FullReq("gone should", "should", "missing", "skip"),
                    FullReq("advice", "must", "guidance"),
                ),
            )
        ]
    }
    lines = conformance.method_report(cards)
    unproved = _section(lines, "must rows with status check and no proof: 1")
    assert unproved == ["  s/step: bare must"]
    counts = _section(lines, "rows by status")
    assert "  check        3" in counts and "  missing      2" in counts
    assert "  no proof     2" in counts
    gaps = _section(lines, "must rows that differ or are missing")
    assert gaps == [
        "  s/step: [different] odd must -- we use X",
        "  s/step: [missing] gone must -- no source",
    ]


def test_method_report_sections_are_empty_when_nothing_matches():
    cards = {"s": [Card("step", (FullReq("proved", "must", "check", proof="a.py::t"),))]}
    lines = conformance.method_report(cards)
    assert _section(lines, "must rows with status check and no proof: 0") == []
    assert _section(lines, "must rows that differ or are missing") == []


ROADMAP = ("observed_data", "estimation")


class RoadCard(NamedTuple):
    step: str
    roadmap: str = ""
    consumers: tuple = ()


def test_a_card_with_a_known_step_and_real_consumers_passes():
    card = RoadCard(
        "split",
        "observed_data",
        ("conformance:card_problems", "wire:dataset.snapshot/v1.split", "report:Summary"),
    )
    assert conformance.card_problems({"s": [card]}, ROADMAP) == []


def test_a_card_without_a_consumer_fails():
    problems = conformance.card_problems({"s": [RoadCard("split", "observed_data")]}, ROADMAP)
    assert problems == ["s/split: no consumer"]


def test_a_card_with_an_unknown_or_no_roadmap_step_fails():
    cards = [
        RoadCard("split", "data_cleaning", ("report:Summary",)),
        RoadCard("fitness", "", ("report:Summary",)),
    ]
    assert conformance.card_problems({"s": cards}, ROADMAP) == [
        "s/split: roadmap step 'data_cleaning' is not in the list",
        "s/fitness: no roadmap step",
    ]


def test_a_consumer_that_does_not_import_fails():
    consumers = (
        "conformance:no_such_function",
        "no_such_module:read",
        "conformance",
        "wire:",
        "report:",
    )
    problems = conformance.card_problems(
        {"s": [RoadCard("split", "estimation", consumers)]}, ROADMAP
    )
    assert problems == [f"s/split: consumer {c!r} does not resolve" for c in consumers]


def test_a_proof_that_names_a_real_test_passes(workspace):
    assert conformance.check_proofs(workspace, ["libs/lib/tests/test_real.py::test_it_holds"]) == []


def test_a_proof_that_names_a_missing_test_is_reported(workspace):
    good = "libs/lib/tests/test_real.py::test_it_holds"
    bad = "libs/lib/tests/test_real.py::test_it_was_renamed"
    problems = conformance.check_proofs(workspace, [good, bad])
    assert len(problems) == 1 and problems[0].startswith(bad)


def test_a_proof_in_a_missing_file_or_outside_any_project_is_reported(workspace):
    missing_file = "libs/lib/tests/test_gone.py::test_it_holds"
    outside = "elsewhere/test_real.py::test_it_holds"
    no_test = "libs/lib/tests/test_real.py"
    problems = conformance.check_proofs(workspace, [missing_file, outside, no_test])
    assert sorted(p.split(":")[0] for p in problems) == sorted(
        [missing_file.split(":")[0], outside.split(":")[0], no_test]
    )
