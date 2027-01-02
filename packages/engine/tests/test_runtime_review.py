"""A gate answered after an engine restart leaves the run resumable."""

from logos_engine.testing.harness import keys


async def test_a_gate_answered_after_a_restart_stays_resumable(make):
    h = await make()
    run_id = await h.create("light")
    gate = (await h.wait_phase(run_id, "awaiting_researcher"))["open_gate"]
    await h.wait_delivered(run_id)
    before = len(h.platform.events)
    await h.restart()  # no keys in memory
    state = await h.state(run_id)
    assert state["phase"] == "awaiting_researcher"
    assert state["open_gate"]["gate_id"] == gate["gate_id"]
    early = await h.resume(run_id, keys())  # the gate is still open: the run is not paused
    assert early.status_code == 409 and early.json()["code"] == "RUN_NOT_PAUSED"
    answered = await h.answer(run_id, gate["gate_id"])
    assert answered.json()["phase"] == "paused" and answered.json()["pause_reason"] == "interrupted"
    await h.wait_delivered(run_id)
    # The order the Platform relies on; it leaves `awaiting_review` at the gate's close
    new = h.platform.events[before:]
    assert new[0].type == "run.gate_closed"
    last = [e for e in new if e.type == "run.phase_changed"][-1]
    assert last.payload["reason"] == "interrupted" and new.index(last) > 0
    resumed = await h.resume(run_id, keys())
    assert resumed.status_code == 200
    await h.wait_phase(run_id, "published")
