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
