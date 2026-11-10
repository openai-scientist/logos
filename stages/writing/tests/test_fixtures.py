"""The whole run on each kind of record the stage must handle: a regression, a null result, a
failed run, a minimal record, and a record whose preprocessing leaked the test data."""

import json

import pytest

from .support.data import (
    f1_leak_bytes,
    f2_regression_bytes,
    f3_null_bytes,
    f4_failed_run_bytes,
    f5_minimal_bytes,
)
from .test_engine import _create, _published, _start

FIXTURES = {
    "regression": f2_regression_bytes,
    "null": f3_null_bytes,
    "failed_run": f4_failed_run_bytes,
    "minimal": f5_minimal_bytes,
}


@pytest.mark.parametrize("kind", list(FIXTURES))
async def test_every_kind_of_record_ends_in_a_published_paper(tmp_path, kind):
    h = await _start(tmp_path)
    try:
        files = await _published(h, await _create(h, "auto", FIXTURES[kind]()))
        paper = files["paper.md"][1].decode()
        assert paper.startswith("> **Draft") or paper.startswith("#")
        rounds = json.loads(files["DeskLetter.json"][1])["rounds"]
        # A null result, a failed run reported, a regression or a short record is never a
        # reason for the editor to hold the paper.
        assert rounds[-1]["outcome"] == "send", rounds[-1]
        verification = json.loads(files["verification.json"][1])
        if kind == "null":
            assert all(v["verdict"] in ("not_shown", "deferred") for v in verification["verdicts"])
        if kind == "regression":
            assert rounds[-1]["pipeline"] == "regression"
            essentials = {e["path"]: e for e in rounds[-1]["essentials"]}
            assert not essentials["protocol.specification.outcome"]["missing"]
    finally:
        await h.stop()


async def test_a_leak_the_record_states_is_said_in_the_methods_as_it_was(tmp_path):
    h = await _start(tmp_path)
    try:
        files = await _published(h, await _create(h, "auto", f1_leak_bytes()))
        paper = files["paper.md"][1].decode()
        assert "fitted on the full dataset" in paper
        checklist = (
            files["ReportingChecklist.md"][1].decode() if "ReportingChecklist.md" in files else ""
        )
        assert "6a" in checklist or checklist == ""
    finally:
        await h.stop()
