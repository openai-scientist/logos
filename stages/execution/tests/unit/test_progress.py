"""While the results are sealed, code says which program it computes, its place and the count,
and nothing a result holds: every field of the event comes from the locked plan. After the unseal
the rerun says the same of every program it computes again."""

import pytest

from logos_execution import programs
from logos_execution.workspace import mapping, plan_of
from tests.support import world

FIELDS = {"type", "summary", "phase", "place", "total", "entry_id", "hypothesis_id", "kind"}


@pytest.fixture(scope="module")
def w(tmp_path_factory):
    return world.build(tmp_path_factory.mktemp("progress"), comparison=True)


def progress(ctx, phase):
    return [e for e in ctx.events if e["type"] == programs.PROGRESS and e["phase"] == phase]


def test_the_sealed_analysis_names_each_program_by_its_place_and_the_count(w):
    ctx, ws = world.prepared(w)
    said = progress(ctx, programs.SEALED)
    order = programs.sealed_order(plan_of(ws))
    assert [e["entry_id"] for e in said] == [s.entry_id for s in order]
    assert [e["place"] for e in said] == list(range(1, len(order) + 1))
    assert {e["total"] for e in said} == {len(order)}
    assert set(mapping(ws, "envelope")) == {e["entry_id"] for e in said}
    assert any(e["entry_id"] == "H1-fork-wide_adjustment" for e in said)
    for event in said:
        assert set(event) == FIELDS
        assert event["summary"].endswith(
            f"program {event['place']} of {event['total']}, {event['entry_id']}"
        )


def test_the_events_stay_the_same_when_every_result_changes(w, monkeypatch):
    ctx, ws = world.prepared(w)
    computed = programs.compute

    def other(ctx, ws, slot):
        result = computed(ctx, ws, slot)
        if result.get("estimate"):
            result["estimate"] = {**result["estimate"], "value": -result["estimate"]["value"]}
        return result

    monkeypatch.setattr(programs, "compute", other)
    ctx2, ws2 = world.prepared(w)
    # positive control: the posted results differ
    hashes = {k: v.get("result_sha256") for k, v in mapping(ws, "envelope").items()}
    hashes2 = {k: v.get("result_sha256") for k, v in mapping(ws2, "envelope").items()}
    assert hashes.keys() == hashes2.keys() and hashes != hashes2
    assert progress(ctx2, programs.SEALED) == progress(ctx, programs.SEALED)


def test_the_rerun_after_the_unseal_names_each_program_it_computes_again(w):
    ctx, ws = world.prepared(w)
    assert progress(ctx, programs.RERUN) == []
    assert world.call(ctx, ws, "request_unseal")["ok"]
    said = progress(ctx, programs.RERUN)
    receipts = programs.receipts(ws)
    assert [e["entry_id"] for e in said] == [
        s.entry_id for s in programs.slots(plan_of(ws), sensitivity=True) if s.entry_id in receipts
    ]
    assert [e["place"] for e in said] == list(range(1, len(said) + 1))
    assert {e["total"] for e in said} == {len(said)}
    assert all(set(e) == FIELDS for e in said)
