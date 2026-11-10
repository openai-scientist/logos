"""A reviewer that may read stored records: what it can read, that it can change nothing, and that
its reads are bounded. With no records, or with reading off, a review is one call as before."""

import json

from logos_engine.agent import Reply, Usage
from logos_engine.harness import Actor, HarnessSettings, Workspace, bound_workspace, object_guard
from logos_engine.harness.guard import READ_CHARS
from logos_engine.harness.review import REVIEWERS_FAILED, Verification
from logos_engine.testing import tool_reply

from .toy_engine import ToyCtx

OBJECT = {"hypotheses": [{"statement": "Remote work raises pay"}]}
CARD = {"card_id": "c1", "quote": "Teleworkers reported no difference in pay"}
SECRET = "the sealed estimate 0.4172"
FOUND = {
    "category": "evidence_fit",
    "severity": "blocking",
    "anchor": "[hypotheses.0.statement]",
    "evidence": "Remote work raises pay",
    "failure_scenario": "the card says no difference",
    "fix": "state no difference",
}


def _read(**args):
    return tool_reply(("read_record", args))


def _finish(*findings):
    return tool_reply(("finish", {"findings": list(findings)}))


def _guard(records, *, render=lambda ws: OBJECT):
    return object_guard(
        "the Skeptic",
        {"evidence_fit"},
        "Check each claim against its card.",
        render,
        object_name="set",
        max_chars=10_000,
        records=records,
    )


async def _review(guard, *replies, **settings):
    ctx = ToyCtx(list(replies), budget=1_000_000)
    ctx.settings = HarnessSettings(**settings)
    ws = Workspace(ctx)
    with bound_workspace(ws):
        found = await guard.review(ctx, None)
    return ctx, ws, found


def _results(ctx):
    """The text of every tool result the model was sent, in the last request."""
    return [m["content"] for m in ctx.llm.sent[-1][0] if m["role"] == "tool"]


async def test_a_reviewer_reads_a_card_and_its_finding_is_confirmed():
    records = {"cards": {"c1": CARD}}
    guard = _guard(lambda ws: records)
    ctx, ws, found = await _review(guard, _read(name="cards", key="c1"), _finish(FOUND))
    # positive control: the record text reached the model
    assert any("Teleworkers reported no difference" in r for r in _results(ctx))
    [finding] = found
    assert finding.anchor == "set.hypotheses.0.statement"
    with bound_workspace(ws):
        assert await guard.verify(ctx, finding) is Verification.confirmed
    assert not ws.get(REVIEWERS_FAILED)


async def test_the_only_tool_besides_finish_is_the_read_tool_and_it_changes_nothing():
    guard = _guard(lambda ws: {"cards": {"c1": CARD}})
    ctx, ws, _ = await _review(guard, _finish())
    assert sorted(ctx.llm.sent[0][1]) == ["finish", "read_record"]
    ctx, ws, _ = await _review(
        guard, _read(name="cards", key="c1"), _read(name="cards", offset=3), _finish()
    )
    assert ws.names() == [] and ctx.writes == {}


async def test_a_name_that_is_not_listed_is_not_readable_and_leaks_nothing():
    # the data host's answers are in the workspace; the stage lists only what a reviewer may see
    guard = _guard(lambda ws: {"cards": {"c1": CARD}})
    ctx, ws, _ = await _review(
        guard, _read(name="release_answers"), _read(name="cards", key="release_answers"), _finish()
    )
    results = _results(ctx)
    assert any("no record named 'release_answers'" in r for r in results)
    assert any("has no entry 'release_answers'" in r for r in results)
    assert all(SECRET not in r for r in results)


async def test_a_secret_in_the_workspace_is_not_read_unless_the_stage_lists_it():
    def records(ws):
        return {"cards": {"c1": CARD}}  # lists no unseal and no estimate

    guard = _guard(records)
    ctx = ToyCtx([_read(name="unseal"), _finish()], budget=1_000_000)
    ws = Workspace(ctx)
    ws.put("unseal", {"estimate": SECRET}, Actor.code)
    with bound_workspace(ws):
        await guard.review(ctx, None)
    assert all(SECRET not in r for r in _results(ctx))


async def test_a_long_record_comes_in_parts():
    text = "word " * (READ_CHARS // 2)
    guard = _guard(lambda ws: {"papers": {"c1": {"abstract": text}}})
    ctx, _, _ = await _review(
        guard,
        _read(name="papers", key="c1"),
        _read(name="papers", key="c1", offset=READ_CHARS),
        _finish(),
    )
    first, second = [json.loads(r.split("\n", 1)[1].rsplit("\n", 1)[0]) for r in _results(ctx)]
    assert first["truncated"] and first["next_offset"] == READ_CHARS
    assert len(first["value"]) == READ_CHARS and second["value"]


async def test_reads_stop_at_the_turn_setting_and_the_review_is_recorded_as_no_answer():
    guard = _guard(lambda ws: {"cards": {"c1": CARD}})
    ctx, ws, found = await _review(
        guard, _read(name="cards", key="c1"), review_read_turns=2
    )  # the last reply repeats: the model reads for ever
    assert found == []
    assert ctx.llm.calls <= 4
    assert "the Skeptic" in ws.get(REVIEWERS_FAILED)


async def test_the_token_setting_caps_a_review_that_reads(monkeypatch):
    from logos_engine.harness import guard as guard_module

    given = []
    real = guard_module.run_agent

    async def spy(*args, **kwargs):
        given.append(kwargs["limits"])
        return await real(*args, **kwargs)

    monkeypatch.setattr(guard_module, "run_agent", spy)
    guard = _guard(lambda ws: {"cards": {"c1": CARD}})
    await _review(guard, _finish(), review_read_turns=3, review_read_tokens=20_000)
    assert (given[0].max_turns, given[0].max_tokens) == (5, 20_000)


async def test_no_records_or_no_read_turns_is_one_call_with_no_tool():
    answer = Reply(content=json.dumps({"findings": [FOUND]}), usage=Usage(10, 5))
    for guard, settings in (
        (_guard(None), {}),
        (_guard(lambda ws: {}), {}),
        (_guard(lambda ws: {"cards": {"c1": CARD}}), {"review_read_turns": 0}),
    ):
        ctx, _, found = await _review(guard, answer, **settings)
        assert ctx.llm.calls == 1 and ctx.llm.sent[0][1] == []
        assert [f.anchor for f in found] == ["set.hypotheses.0.statement"]


async def test_a_reviewer_that_reads_nothing_costs_one_call():
    guard = _guard(lambda ws: {"cards": {"c1": CARD}})
    ctx, _, found = await _review(guard, _finish(FOUND))
    assert ctx.llm.calls == 1 and len(found) == 1


async def test_the_task_lists_the_records_and_the_prompt_limits_reading():
    guard = _guard(lambda ws: {"cards": {"c1": CARD}})
    ctx, _, _ = await _review(guard, _finish())
    messages = ctx.llm.sent[0][0]
    assert (
        "RECORDS you may read" in messages[-1]["content"] and "- cards" in messages[-1]["content"]
    )
    assert "never read to look for style" in messages[0]["content"]


async def test_a_reviewer_that_answers_in_text_after_its_last_read_still_gets_to_answer():
    guard = _guard(lambda ws: {"cards": {"c1": CARD}})
    text = Reply(content=json.dumps({"findings": [FOUND]}), usage=Usage(10, 5))
    reads = [_read(name="cards", key="c1") for _ in range(2)]
    ctx, ws, found = await _review(guard, *reads, text, _finish(FOUND), review_read_turns=2)
    assert [f.anchor for f in found] == ["set.hypotheses.0.statement"]
    assert not ws.get(REVIEWERS_FAILED)
    assert any("call finish" in m["content"] for m in ctx.llm.sent[-1][0] if m["role"] == "user")


async def test_a_reviewer_that_never_calls_finish_is_recorded_as_not_done():
    guard = _guard(lambda ws: {"cards": {"c1": CARD}})
    text = Reply(content="the output looks fine", usage=Usage(10, 5))
    ctx, ws, found = await _review(guard, text, text, text, review_read_turns=1)
    assert found == [] and ctx.llm.calls == 3
    assert ws.get(REVIEWERS_FAILED)
