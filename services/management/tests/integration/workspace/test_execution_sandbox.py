"""An analysis beside the plan in the real sandbox (Docker, the data stage's image, network off):
the prelude's marks reach the platform from the container (integrity rule 2, no peeking). What
each mark means, and code that breaks them, is in ``unit/workspace/test_execution_folds.py``."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from management.workspace import sandbox
from management.workspace.execution import service
from tests.unit.workspace.test_execution_folds import run_analyse


@pytest.mark.slow
async def test_the_marks_of_an_analysis_come_out_of_the_docker_sandbox(tmp_path, monkeypatch):
    found = sandbox.client_and_options(SimpleNamespace())
    if found is None:
        pytest.skip(f"no Docker sandbox: Docker or the image {sandbox.image()} is missing")
    # read under another name (no word of the code says folds() and the locked model fitted
    code = "d = globals()['fol' + 'ds'](CONFIG)\nm = runfn.build(CONFIG, 1)\nprint(len(d))\n"
    kept, config = await run_analyse(tmp_path, monkeypatch, code, found)
    body = kept[-1][1]
    assert [k for k, _ in kept] == [service.SEEN, service.ANALYSIS], body.get("failure")
    assert body["results_read"] == [{"folds": config}]
    assert body["prelude"] == {"finished": True, "intact": True}
    assert body["locked_model_fitted"] and body["findings"]
