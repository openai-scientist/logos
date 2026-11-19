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


def _capabilities(*families):
    return {"families": [{"family": name} for name in families]}


@pytest.mark.parametrize(
    "families,step",
    [
        ([], "profile"),
        (["data_card"], "quality"),
        (["data_card", "table_quality"], "keys"),
        (["data_card", "table_quality", "key_uniqueness", "table_row_count"], "hash"),
    ],
)
def test_a_missing_core_family_ends_with_a_capability_error(tmp_path, families, step):
    with pytest.raises(StepError) as caught:
        prepared(tmp_path, local=True, dataset={"runner_capabilities": _capabilities(*families)})
    assert caught.value.code == "LOCAL_NODE_CAPABILITY"
    assert ("data card" if step == "profile" else step) in str(caught.value)


def test_core_families_allow_the_prelude_to_continue_without_optional_checks(tmp_path):
    ctx, ws = prepared(
        tmp_path,
        local=True,
        dataset={
            "runner_capabilities": _capabilities(
                "data_card", "table_quality", "key_uniqueness", "table_fingerprint"
            )
        },
    )
    assert ws.get("data_card")["variables"]
    assert {c.op for r in ctx.sent if r.table for c in r.table.calls} == {"quality", "keys", "hash"}
    for step in ("missingness", "text_variants", "screening", "overlap"):
        assert (
            f"Not computed on the Local Node: {step} (unsupported)." in ws.get("data_card")["gaps"]
        )


def test_node_complete_counts_capability_decides_a_local_split(tmp_path):
    from logos_dataset.handoff import build_snapshot
    from logos_dataset.items import check_split

    ctx, ws = prepared(
        tmp_path,
        local=True,
        dataset={
            "runner_capabilities": _capabilities(
                "data_card",
                "table_quality",
                "key_uniqueness",
                "table_fingerprint",
                "complete_counts",
            )
        },
    )
    mapped(ctx, ws)
    complete_calls = [
        c
        for request in ctx.sent
        if request.table
        for c in request.table.calls
        if c.op == "complete"
    ]
    assert any(c.args.get("split") for c in complete_calls)
    assert check_split(ws).ok
    assert build_snapshot(ws).split


@pytest.mark.parametrize("blocking_finding", [False, True])
async def test_dataset_review_recommends_send_back_for_an_unfinished_split(
    tmp_path,
    blocking_finding,
):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, Mock

    from logos_engine.context import Answer
    from logos_engine.harness.stage_review import SEND_BACK, ask_stage_review

    from logos_dataset.review import split_concern

    ctx, ws = prepared(tmp_path)
    risks = []
    if blocking_finding:
        mapped(ctx, ws)
        risks = [
            {
                "anchor": "snapshot.split",
                "severity": "blocking",
                "failure_scenario": "Copied rows cross split parts.",
            }
        ]
    journal = SimpleNamespace(
        state=SimpleNamespace(
            stage_review=None, inbox=[], status={}, review={"known_risks": risks}
        ),
        save=Mock(),
    )
    ask = AsyncMock(
        return_value=Answer(by="agent", option_id=SEND_BACK, label="Send it back", text="")
    )
    await ask_stage_review(
        SimpleNamespace(ask_async=ask),
        journal,
        ws,
        {},
        review_object="snapshot",
        revise=None,
        after_revise=AsyncMock(),
        max_rounds=2,
        header="Dataset review",
        concern=split_concern,
    )
    prompt, options, default, _ = ask.await_args.args
    assert "split" in prompt
    assert default == SEND_BACK
    assert [option.id for option in options if "(recommended)" in option.label] == [SEND_BACK]


@pytest.mark.parametrize("op", ["missingness", "text_variants", "screening"])
@pytest.mark.parametrize("reason", ["unsupported", "disclosure", "budget_exhausted"])
def test_optional_computation_refusals_leave_gaps_and_do_not_retry(
    tmp_path, monkeypatch, reason, op
):
    real = support.runner_jobs

    def refusing(path):
        answer = real(path)

        def jobs(request):
            if request.table and request.table.calls[0].op == op:
                return JobResult(status="not_computed", error=reason, runner_version="0")
            return answer(request)

        return jobs

    monkeypatch.setattr(support, "runner_jobs", refusing)
    ctx, ws = prepared(tmp_path, local=True, fresh=True)
    assert f"Not computed on the Local Node: {op} ({reason})." in ws.get("data_card")["gaps"]
    assert sum(bool(r.table and r.table.calls[0].op == op) for r in ctx.sent) == 1


@pytest.mark.parametrize("kind", ["profile", "table"])
def test_a_refused_core_job_ends_with_a_capability_error(tmp_path, monkeypatch, kind):
    real = support.runner_jobs
    sent = []

    def refusing(path):
        answer = real(path)

        def jobs(request):
            sent.append(request)
            if request.kind == kind:
                return JobResult(status="not_computed", error="unsupported", runner_version="0")
            return answer(request)

        return jobs

    monkeypatch.setattr(support, "runner_jobs", refusing)
    with pytest.raises(StepError) as caught:
        prepared(tmp_path, local=True, fresh=True)
    assert caught.value.code == "LOCAL_NODE_CAPABILITY"
    assert all(
        not r.table or [c.op for c in r.table.calls] == ["quality", "keys", "hash"] for r in sent
    )


def test_a_null_manifest_preserves_the_existing_runner_calls(tmp_path):
    ctx, _ = prepared(tmp_path, local=True, dataset={"runner_capabilities": None})
    assert [c.op for c in ctx.sent[1].table.calls] == ["quality", "keys", "hash"]
    assert any(r.table and r.table.calls[0].op == "screening" for r in ctx.sent)


@pytest.mark.parametrize("reason", ["unsupported", "budget_exhausted"])
def test_a_refused_recipe_keeps_its_gap_when_the_recipe_is_rolled_back(tmp_path, reason):
    from logos_dataset import derived

    ctx, ws = prepared(tmp_path, local=True)
    real = ctx.jobs

    def refuse_recipe(request):
        if request.table and any(c.op == "recipe" for c in request.table.calls):
            return JobResult(status="not_computed", error=reason, runner_version="0")
        return real(request)

    ctx.jobs = refuse_recipe
    before = ws.get("cleaning_recipe")
    message = f"Not computed on the Local Node: recipe ({reason})."
    assert derived.store_recipe(ctx, ws, []) == message
    assert ws.get("cleaning_recipe") == before
    assert ws.get("data_card")["gaps"].count(message) == 1


@pytest.mark.parametrize("mode", ["unsupported", "not_computed"])
def test_check_tools_keep_uncomputed_definitions_and_return_fixed_refusals(tmp_path, mode):
    from logos_dataset import derived

    ctx, ws = prepared(tmp_path, local=True)
    existing = one_check(
        ctx, ws, id="prior", kind="not_missing", columns=["JobSat"], source_mark="model"
    )
    assert existing["accepted"]
    if mode == "unsupported":
        ctx.params["dataset"]["runner_capabilities"] = _capabilities(
            "data_card", "table_quality", "key_uniqueness", "table_fingerprint"
        )
    else:
        real = ctx.jobs

        def refuse_checks(request):
            if request.table and any(c.op == "checks" for c in request.table.calls):
                return JobResult(status="not_computed", error="disclosure", runner_version="0")
            return real(request)

        ctx.jobs = refuse_checks
    proposed = one_check(
        ctx, ws, id="pending", kind="not_missing", columns=["WorkExp"], source_mark="model"
    )
    assert proposed["refused"][0]["error"] == derived.CHECK_NOT_COMPUTED
    assert "pending" in {c["id"] for c in ws.get("data_checks")["checks"]}
    assert "pending" not in ws.get("data_checks")["runs"]
    replaced = call(
        ctx,
        ws,
        "replace_check",
        replaces="prior",
        check={
            "id": "replacement",
            "kind": "not_missing",
            "columns": ["YearsCode"],
            "source_mark": "model",
        },
    )
    assert replaced["error"] == derived.CHECK_NOT_COMPUTED
    assert "replacement" in {c["id"] for c in ws.get("data_checks")["checks"]}
    assert "replacement" not in ws.get("data_checks")["runs"]
    row = call(
        ctx,
        ws,
        "set_dictionary_row",
        rows=[
            {
                "column": "JobSat",
                "min": 1,
                "max": 10,
                "rule_source": "model",
            }
        ],
    )
    assert row["refused"][0]["error"] == derived.CHECK_NOT_COMPUTED
    assert any(c["origin"] == "dictionary" for c in ws.get("data_checks")["checks"])
    assert any("Not computed on the Local Node: checks" in g for g in ws.get("data_card")["gaps"])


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


def _withheld_node_jobs(monkeypatch):
    real = support.runner_jobs
    sent = []

    def node(path):
        python_runner = real(path)

        def jobs(request):
            sent.append(request)
            result = python_runner(request)
            if result.profile is not None:
                for variable in result.profile.variables:
                    variable.flags.append("levels_withheld")
                    variable.label = None
                    variable.values = []
                    variable.missing_values = []
                    variable.summary.min = None
                    variable.summary.p25 = None
                    variable.summary.median = None
                    variable.summary.p75 = None
                    variable.summary.max = None
                result.profile.variables[-1].kind = "multi_response"
                result.profile.variables[-1].delimiter = None
                result.profile.variables[-1].summary.n_valid = None
                result.profile.variables[-1].summary.n_missing = None
                result.profile.variables[-1].summary.n_distinct = None
            return result

        return jobs

    monkeypatch.setattr(support, "runner_jobs", node)
    return sent


def test_a_node_card_is_received_before_missing_core_families_end_the_prelude(
    tmp_path, monkeypatch
):
    sent = _withheld_node_jobs(monkeypatch)
    with pytest.raises(StepError) as caught:
        prepared(
            tmp_path,
            local=True,
            validation=False,
            fresh=True,
            dataset={"runner_capabilities": _capabilities("data_card")},
        )
    assert caught.value.code == "LOCAL_NODE_CAPABILITY"
    assert "quality" in str(caught.value)
    assert [request.kind for request in sent] == ["profile"]


def test_a_withheld_card_keeps_fixed_gaps_and_never_invents_category_values(tmp_path, monkeypatch):
    _withheld_node_jobs(monkeypatch)
    ctx, ws = prepared(
        tmp_path,
        local=True,
        validation=False,
        fresh=True,
        dataset={
            "runner_capabilities": _capabilities(
                "data_card", "table_quality", "key_uniqueness", "table_fingerprint"
            ),
        },
    )
    card = ws.get("data_card")
    assert card["variables"]
    assert all(
        not v["values"] and v["label"] is None and v["summary"]["median"] is None
        for v in card["variables"]
    )
    for step in ("text_variants", "value_labels", "recode"):
        assert f"Not computed on the Local Node: {step} (levels withheld)." in card["gaps"]
    column = card["variables"][0]["name"]
    answer = call(
        ctx,
        ws,
        "propose_check",
        checks=[
            {
                "kind": "levels",
                "columns": [column],
                "params": {"allowed": ["invented"]},
                "source_mark": "model",
            }
        ],
    )
    assert "levels withheld" in str(answer)
    assert not ws.get("data_checks")["checks"]


def test_a_node_prelude_keeps_suppressed_core_values_and_fixed_gaps(tmp_path, monkeypatch):
    from logos_dataset.workspace import shown_to_a_model

    real = support.runner_jobs

    def node(path):
        python_runner = real(path)

        def jobs(request):
            result = python_runner(request)
            if request.table and request.table.calls[0].op == "quality":
                quality = result.table[0]["quality"]
                quality["duplicate_rows"] = None
                quality["timeliness"] = {
                    "value": None,
                    "reason": "not shown at this disclosure level",
                }
                for dims in quality["columns"].values():
                    dims["completeness"] = {"value": None, "reason": "near_complete"}
                    dims["uniqueness"] = {"value": None, "reason": "near_unique"}
                for report in result.table[1]["keys"].values():
                    report["missing"] = None
            return result

        return jobs

    monkeypatch.setattr(support, "runner_jobs", node)
    _, ws = prepared(
        tmp_path,
        local=True,
        fresh=True,
        dataset={
            "runner_capabilities": _capabilities(
                "data_card", "table_quality", "key_uniqueness", "table_fingerprint"
            ),
        },
    )
    assert ws.get("cleaning_recipe")["hash"]
    shown = shown_to_a_model(ws, "profile")["primary"]
    assert shown["duplicate_rows"] is None
    assert all(dims["completeness"]["value"] is None for dims in shown["columns"].values())
    assert not any(a["kind"] == "duplicate_rows" for a in ws.get("anomalies"))
    gaps = ws.get("data_card")["gaps"]
    for gap in (
        "near-zero duplicates withheld",
        "near_complete completeness withheld",
        "near_unique uniqueness withheld",
    ):
        assert gap in gaps
    assert "Not computed on the Local Node: screening (unsupported)." in gaps
