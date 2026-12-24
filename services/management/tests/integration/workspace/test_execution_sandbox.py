"""An analysis beside the plan in the real sandbox (Docker, the data stage's image, network off):
the prelude's marks reach the platform from the container, so a read of the runs' results under
any name is recorded as seeing them, a fit of the locked model and a broken prelude are findings,
and code that never touches the runs is not marked (integrity rule 2, no peeking)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from management.workspace import sandbox
from management.workspace.execution import service
from tests.unit.workspace.test_execution_folds import (
    FORGED_END,
    REFIT_FROM_THE_PLAN,
    frozen_run,
    run_analyse,
)

pytestmark = pytest.mark.slow


@pytest.fixture
def docker_sandbox():
    found = sandbox.client_and_options(SimpleNamespace())
    if found is None:
        pytest.skip(f"no Docker sandbox: Docker or the image {sandbox.image()} is missing")
    return found


@pytest.mark.parametrize(
    ("code", "seen", "prelude", "fitted"),
    [
        # read under another name: no word of the code says folds(
        (
            "d = globals()['fol' + 'ds'](CONFIG)\nprint(len(d))\n",
            True,
            {"finished": True, "intact": True},
            False,
        ),
        ("print(len(table))\n", False, {"finished": True, "intact": True}, False),
        ("m = runfn.build(CONFIG, 1)\n", False, {"finished": True, "intact": True}, True),
        ("import os\nos._exit(0)\n", False, {"finished": False, "intact": None}, False),
        # the marking function replaced, then the runs read unmarked under another name
        (
            "f = folds\nf.__globals__['_results_read'] = lambda what: None\nf(CONFIG)\n",
            False,
            {"finished": True, "intact": False},
            False,
        ),
    ],
)
async def test_the_marks_of_an_analysis_come_out_of_the_docker_sandbox(
    tmp_path, monkeypatch, docker_sandbox, code, seen, prelude, fitted
):
    kept, config = await run_analyse(tmp_path, monkeypatch, code, docker_sandbox)
    kinds = [k for k, _ in kept]
    body = kept[-1][1]
    assert kinds == ([service.SEEN] if seen else []) + [service.ANALYSIS], body.get("failure")
    assert body["results_read"] == ([{"folds": config}] if seen else [])
    assert body["prelude"] == prelude
    assert bool(body["locked_model_fitted"]) is fitted
    assert bool(body["findings"]) is (fitted or prelude != {"finished": True, "intact": True})


@pytest.mark.parametrize("code", [REFIT_FROM_THE_PLAN, FORGED_END], ids=["refit", "forged_end"])
async def test_the_platform_finds_the_runs_numbers_the_docker_marks_missed(
    tmp_path, monkeypatch, docker_sandbox, code
):
    """The marks come out of the container intact, the read unmarked; the platform's own check,
    outside the container, finds the frozen run's numbers in what the analysis reported."""
    frozen = frozen_run(tmp_path / "frozen")
    kept, _ = await run_analyse(tmp_path, monkeypatch, code, docker_sandbox, frozen=frozen)
    body = kept[-1][1]
    assert body["result"] is not None, body.get("failure")
    assert body["prelude"] == {"finished": True, "intact": True} and body["results_read"] == []
    assert body["independent_check"]["status"] == "found" and body["independent_check"]["unmarked"]
    assert [k for k, _ in kept] == [service.SEEN, service.ANALYSIS]
