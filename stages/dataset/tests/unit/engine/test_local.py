"""A dataset that stays on the researcher's machine: a runner there answers what the engine
computes over a file it holds, with the same code, so the run comes out the same."""

from __future__ import annotations

import pytest

from tests.support import call, prepared


@pytest.fixture
def both(tmp_path):
    for name in ("platform", "local"):
        (tmp_path / name).mkdir()
    held = prepared(tmp_path / "platform")
    away = prepared(tmp_path / "local", local=True)
    return held, away


def test_the_local_path_reads_no_file_and_sends_only_jobs(both):
    _, (ctx, ws) = both
    assert not any(n.startswith("tables.primary") for n in ctx.files)
    assert {r.kind for r in ctx.sent} == {"profile", "table"}
    assert all(r.dataset_version_id == "dv-local" for r in ctx.sent)
    primary = ws.get("sources")[0]
    assert (primary["location"], primary["dataset_version_id"]) == ("local", "dv-local")


def test_a_join_with_a_local_source_is_refused(both):
    _, (ctx, ws) = both
    found = call(ctx, ws, "propose_join", left="primary", right="validation", key="ResponseId")
    assert "would have to leave that machine" in str(found)
