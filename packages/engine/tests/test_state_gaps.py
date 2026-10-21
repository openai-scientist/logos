"""G7: the event order the Platform relies on when a gate is answered after an engine restart."""

from logos_engine.testing.harness import keys


async def test_g7_gate_answered_after_a_restart_closes_the_gate_before_it_reports_interrupted(make):
    h = await make()
    run_id = await h.create("light")
    gate = (await h.wait_phase(run_id, "awaiting_researcher"))["open_gate"]
    await h.wait_delivered(run_id)
    before = len(h.platform.events)

    await h.restart()  # no keys in memory
    answered = await h.answer(run_id, gate["gate_id"])
    assert answered.json()["phase"] == "paused" and answered.json()["pause_reason"] == "interrupted"
    await h.wait_delivered(run_id)

    new = h.platform.events[before:]
    assert new[0].type == "run.gate_closed"  # the Platform leaves `awaiting_review` here
    last = [e for e in new if e.type == "run.phase_changed"][-1]
    assert last.payload["reason"] == "interrupted"
    assert new.index(last) > 0

    assert (await h.resume(run_id, keys())).status_code == 200  # keys sent by the Platform resume
    await h.wait_phase(run_id, "published")
