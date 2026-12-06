"""A reviewer that may read stored records: what it can read, and that it can change nothing."""

import json

import pytest

from logos_engine.harness import Actor, HarnessSettings, Workspace, bound_workspace, object_guard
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


@pytest.mark.parametrize("batch", [False, True])
async def test_a_reviewer_reads_a_card_and_its_finding_is_confirmed(batch):
    cards = {"c1": CARD}
    if batch:
        cards |= {f"c{i}": {"quote": "source detail " * 200} for i in range(2, 10)}
    records = {"cards": cards}
    guard = _guard(lambda ws: records)
    args = {"keys": list(cards)} if batch else {"key": "c1"}
    ctx, ws, found = await _review(guard, _read(name="cards", **args), _finish(FOUND))
    # positive control: the record text reached the model
    assert any("Teleworkers reported no difference" in r for r in _results(ctx))
    if batch:
        [result] = _results(ctx)
        data = json.loads(result.split("\n", 1)[1].rsplit("\n", 1)[0])
        assert {key: json.loads(entry["value"]) for key, entry in data["entries"].items()} == cards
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
        guard,
        _read(name="release_answers"),
        _read(name="cards", key="release_answers"),
        _read(name="cards", keys=["c1", "release_answers"]),
        _finish(),
    )
    results = _results(ctx)
    assert any("no record named 'release_answers'" in r for r in results)
    assert any("has no entry 'release_answers'" in r for r in results)
    assert any("Teleworkers reported no difference" in r for r in results)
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
