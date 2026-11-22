"""Outcome approval and the exploration-only job on a signed Local Node."""

import pytest
from logos_contract import JobResult
from logos_contract.actions import CATALOGUE, PermissionPolicy, Presence, Preset
from logos_contract.jobs import LEAKAGE_FLAG, LEAKAGE_NODE_FAMILY, LeakageArgs
from logos_engine.context import Answer
from logos_engine.harness import ActionPipeline, bound_workspace
from logos_engine.harness.loop import _wrapped

from logos_dataset.guards import outcome_guard
from logos_dataset.tools import dataset_tools
from logos_dataset.tools.question import DEFINE_OUTCOME
from tests.support import prepared

CORE = {
    "data_card": "profile",
    "table_quality": "quality",
    "key_uniqueness": "keys",
    "table_fingerprint": "hash",
    "complete_counts": "complete",
}


def capabilities(pin, supported):
    families = [{"family": family, "op": op} for family, op in CORE.items()]
    if supported:
        families += [
            {
                "family": LEAKAGE_NODE_FAMILY,
                "kind": "table",
                "op": "leakage",
                "scopes": ["exploration"],
                "max_calls": 1,
            }
        ]
    return {"families": families, "runtime_pin_sha256": pin * 64}


@pytest.mark.parametrize("first", ["missing", "disclosure", "technical", "outdated_job"])
async def test_local_outcome_keeps_one_approval_and_recovers(tmp_path, monkeypatch, first):
    ctx, ws = prepared(tmp_path, local=True, validation=False)
    info = ctx.params["dataset"]
    info["signed_local_node"] = True
    info["runner_capabilities"] = capabilities("a", first != "missing")
    asked = []

    async def approve(question, *_args, **_kw):
        asked.append(question)
        return Answer(option_id="approve", label="Approve", text="", by="researcher")

    monkeypatch.setattr(
        type(ctx), "ask_async", lambda self, *a, **kw: approve(*a, **kw), raising=False
    )
    action = CATALOGUE[DEFINE_OUTCOME]
    policy = PermissionPolicy(presets={"dataset": Preset.milestones}, presence=Presence.present)
    pipeline = ActionPipeline(ctx, ws, policy, "dataset", [outcome_guard], lambda: None)
    outcome = next(t for t in dataset_tools() if t.tool.name == "define_outcome")
    tool = _wrapped(outcome, action, pipeline)
    inner = ctx.jobs
    sent = []
    failed = first != "missing"

    def run(request):
        if not request.table or request.table.calls[0].op != "leakage":
            return inner(request)
        sent.append(LeakageArgs.model_validate(request.table.calls[0].args))
        if failed:
            if first == "technical":
                return JobResult(
                    status="failed_technical", error="LocalNodeError in run", runner_version="test"
                )
            error = "disclosure" if first == "disclosure" else "unsupported"
            return JobResult(status="not_computed", error=error, runner_version="test")
        return JobResult(
            status="done",
            runner_version="test",
            table=[{"flags": [{"column": "RemoteWork", "flag": LEAKAGE_FLAG}]}],
        )

    ctx.jobs = run
    with bound_workspace(ws):
        assert "error" not in next(
            t for t in dataset_tools() if t.tool.name == "map_question"
        ).tool.run(
            ctx,
            {
                "question": "How does the work setting relate to job satisfaction?",
                "requirements": [
                    {
                        "label": "setting",
                        "kind": "exposure",
                        "columns": ["RemoteWork"],
                        "coverage": "exact",
                    },
                    {
                        "label": "satisfaction",
                        "kind": "outcome",
                        "columns": ["JobSat"],
                        "coverage": "exact",
                    },
                ],
            },
        )
        before = ws.get("split")
        assert before and before["fractions"]["exploration"]
        proposal = {"column": "JobSat"}
        if first == "technical":
            from logos_engine import StepError

            with pytest.raises(StepError, match="runner could not compute"):
                await tool.run(ctx, proposal)
        else:
            assert "error" in await tool.run(ctx, proposal)
        repeated = await tool.run(ctx, proposal)
        assert ws.get("outcome") is None
        assert len(asked) == int(first != "missing")
        if first == "missing":
            assert "Update the Local Node" in repeated["error"] and not sent
        else:
            assert "approved outcome could not be saved" in repeated["error"]
            if first != "technical":
                assert pipeline.entries()[0].chosen == "approve"
            assert len(sent) == (1 if first == "disclosure" else 2)
        assert not pipeline.entries()[-1].chosen
        failed = False
        if first == "technical":
            ctx.run_id += "-rerun"
        else:
            info["runner_capabilities"] = capabilities("b", True)
        result = await tool.run(ctx, proposal)
    assert result["leakage_flags"] == [{"column": "RemoteWork", "flag": LEAKAGE_FLAG}]
    assert ws.get("outcome")["column"] == "JobSat"
    assert ws.get("leakage")["judged"] is True
    assert sent[-1].rows.parts == ["exploration"] and sent[-1].mask_digest == before["mask_digest"]
    assert "ResponseId" not in sent[-1].columns and "JobSat" not in sent[-1].columns
    assert len(asked) == 1 + int(first != "missing")
