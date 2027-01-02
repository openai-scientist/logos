"""The tools that raise and close a request between stages: the Platform only records a request,
so the tool says nothing runs it, and a request is closed only by the stage it was raised to."""

from types import SimpleNamespace

from logos_contract.artifacts import ProjectRecordView, ProjectViews, RequestSettlement

from logos_engine.harness.project import RequestArgs, SettleArgs, _request, _settle


def _ctx(views):
    sent = []
    ctx = SimpleNamespace(
        engine_key="experiment_design",
        language="en",
        project_view_blocking=lambda: views,
        emit=lambda kind, payload, text, check=True: sent.append((kind, payload)),
    )
    return ctx, sent


def _open(rid):
    return ProjectRecordView(
        record_id=rid,
        kind="request",
        run_id="r1",
        recorded_at="2026-12-01T00:00:00Z",
        source="model",
        from_scope="execution",
        to="experiment_design",
        request_kind="change_design",
        reasons=["test the ordered trend"],
        request_state="open",
    )


def test_a_stage_closes_an_open_request_addressed_to_it_and_no_other():
    ctx, sent = _ctx(ProjectViews(run_id="r1", requests=[_open("rec-1")]))
    done = _settle(ctx, SettleArgs(request_id="rec-1", state="answered", reason="done in the plan"))
    assert done["recorded"] is True
    ((kind, payload),) = sent
    assert kind == "experiment_design.request_settled"
    assert RequestSettlement.model_validate(payload).state == "answered"
    # control: an id that is not an open request of this stage closes nothing
    other = _settle(ctx, SettleArgs(request_id="rec-9", state="declined", reason="not mine at all"))
    assert other["recorded"] is False and len(sent) == 1


def test_a_request_says_that_nothing_runs_it_by_itself():
    ctx, sent = _ctx(None)
    args = RequestArgs(to="hypothesis", kind="revisit", reasons=["why not"])
    told = _request(ctx, args)
    assert told["recorded"] is True and told["runs_by_itself"] is False
    assert sent[0][0] == "experiment_design.request_raised"
