"""A dataset that stays on the researcher's machine: a runner there answers what the engine
computes over a file it holds, with the same code, so the run comes out the same."""

from __future__ import annotations

from typing import Any

import pytest
from logos_contract import JobResult
from logos_engine import StepError

from logos_dataset.jsonsafe import to_jsonable
from logos_dataset.prelude import prelude_sources
from tests import support
from tests.support import StubCtx, call, mapped, one_check, prepared

#: The source facts that say where the table lives; everything else must not depend on it.
_WHERE = ("location", "dataset_version_id")


def _session(ctx: StubCtx, ws) -> list[Any]:
    """The work of a run on the pair: every tool here computes over the primary table."""
    mapped(ctx, ws)
    return [
        call(ctx, ws, "define_outcome", column="JobSat"),
        one_check(
            ctx,
            ws,
            kind="range",
            columns=["JobSat"],
            params={"min": 1, "max": 10},
            source_mark="model",
        ),
        one_check(
            ctx,
            ws,
            kind="not_greater",
            columns=["WorkExp", "YearsCode"],
            source_mark="model",
        ),
        call(
            ctx,
            ws,
            "write_recipe_step",
            kind="normalise_text",
            column="Education",
            cites="text:Education",
        ),
        call(
            ctx, ws, "harmonise_pair", primary_column="RemoteWork", validation_column="WorkSetting"
        ),
    ]


def _objects(ws) -> dict[str, Any]:
    """The workspace without the facts that name where the table lives. A local card also states
    the disclosure level the runner applied."""
    found = {name: to_jsonable(ws.get(name)) for name in ws.names()}
    found["sources"] = [{k: v for k, v in s.items() if k not in _WHERE} for s in found["sources"]]
    card = found["data_card"]
    card["source"].pop("dataset_version_id")
    card.pop("disclosure")
    return found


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


def test_a_local_run_ends_with_the_same_workspace_and_tool_answers(both):
    (held_ctx, held_ws), (away_ctx, away_ws) = both
    held, away = _session(held_ctx, held_ws), _session(away_ctx, away_ws)
    assert away == held
    assert _objects(away_ws) == _objects(held_ws)
    assert away_ws.get("cleaning_recipe")["steps"]  # the session did change the table


def test_the_prelude_asks_the_answers_it_stands_on_together_and_each_other_alone(both):
    _, (ctx, _) = both
    assert [r.kind for r in ctx.sent] == ["profile", *["table"] * 5]
    assert [[c.op for c in r.table.calls] for r in ctx.sent[1:4]] == [
        ["quality", "keys", "hash"],
        ["missingness"],
        ["text_variants"],
    ]
    # one job for all the columns of the same name in the validation source
    assert {c.op for c in ctx.sent[4].table.calls} == {"overlap"}
    # the screening goes last, once every other job is done: it runs beside what follows
    assert [c.op for c in ctx.sent[5].table.calls] == ["screening"]


@pytest.mark.parametrize("op", ["missingness", "screening"])
def test_a_runner_that_fails_an_answer_the_stage_can_go_without_leaves_a_gap(
    tmp_path, monkeypatch, op
):
    real = support.runner_jobs

    def failing(path):
        answer = real(path)

        def jobs(request):
            if request.kind == "table" and any(c.op == op for c in request.table.calls):
                return JobResult(
                    status="failed_technical", error="FirewallError in firewall", runner_version="0"
                )
            return answer(request)

        return jobs

    monkeypatch.setattr(support, "runner_jobs", failing)
    _, ws = prepared(tmp_path, local=True, fresh=True)  # no StepError: the stage goes on
    gaps = ws.get("data_card")["gaps"]
    if op == "missingness":
        assert "The runner could not compute the missingness answer: no anomaly from it." in gaps
        assert {s["check_id"] for s in ws.get("skipped_checks")} >= {"near_copy", "scale_shift"}
    else:
        (skipped,) = [s for s in ws.get("skipped_checks") if s["check_id"] == "screening"]
        assert "could not compute" in skipped["reason"]
        assert any(g.startswith("The screening could not run") for g in gaps)


def test_a_file_changed_after_it_was_registered_is_a_clear_error(tmp_path):
    ctx, _ = prepared(tmp_path, local=True)
    ctx.params["dataset"]["sha256"] = "0" * 64
    from logos_engine.harness import Workspace

    with pytest.raises(StepError, match="Register it again"):
        prelude_sources(ctx, Workspace(ctx))  # type: ignore[arg-type]


def test_a_runner_that_does_not_answer_pauses_on_a_clear_error(tmp_path):
    from logos_contract import JobResult
    from logos_engine.harness import Workspace

    ctx, _ = prepared(tmp_path, local=True)
    ctx.jobs = lambda _r: JobResult(
        status="failed_technical", error="timeout in poll", runner_version="0-test"
    )
    with pytest.raises(StepError, match="No runner answered in time"):
        prelude_sources(ctx, Workspace(ctx))  # type: ignore[arg-type]


def test_a_join_with_a_local_source_is_refused(both):
    _, (ctx, ws) = both
    found = call(ctx, ws, "propose_join", left="primary", right="validation", key="ResponseId")
    assert "would have to leave that machine" in str(found)
