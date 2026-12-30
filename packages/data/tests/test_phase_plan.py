import pytest

from logos_data.phase_plan import (
    Exit,
    Output,
    Phase,
    PhasePlan,
    Roles,
    Row,
    failed,
    passed,
    unknown,
)

ROLES = Roles("counts", "judges", "decides")
PLAN = PhasePlan(
    phases=(
        Phase("a", "First", "worth a", ROLES, (Output("oa", "Out A", "holds a"),),
              (Exit("x", "oa", "x holds", "make x", minimum=True),), tools=("tool_x",)),
        Phase("b", "Second", "worth b", ROLES,
              (Output("ob", "Out B", "holds b"), Output("view", "View", "drawn", derived=True)),
              (Exit("y", "ob", "y holds", "make y", integrity=True, minimum=True),
               Exit("z", "ob", "z holds", "make z")), tools=("tool_y",)),
        Phase("c", "Third", "worth c", ROLES, (Output("oc", "Out C", "holds c"),),
              (Exit("w", "oc", "w holds", "make w"),), tools=("tool_y", "tool_w")),
    ),
)  # fmt: skip
NO = failed("not yet")


def _rows(x=NO, y=NO, z=NO, w=NO, c_applies=True, work=(), b_applies=True):
    return {
        "a": Row({"x": x}, True, {"n": 1}),
        "b": Row({"y": y, "z": z}, work=work, applicable=b_applies, why_not="no b here"),
        "c": Row({"w": w}, applicable=c_applies, why_not="no c here"),
    }


def test_states_decisions_and_outputs_come_from_the_criteria_and_the_current_phase():
    out = PLAN.progress(_rows(x=passed("done"), y=passed("ok")), "b")
    assert [p["state"] for p in out] == ["done", "in_progress", "not_started"]
    assert [p["decision"] for p in out] == ["complete", "open", "open"]
    assert out[0]["n"] == 1 and out[1]["value"] == "worth b"
    assert out[1]["roles"] == {"code": "counts", "agent": "judges", "researcher": "decides"}
    assert out[1]["outputs"][0]["made"] is False  # one of its two exits is not met
    y = out[1]["exit"][0]
    assert (y["key"], y["output"], y["state"], y["met"], y["why"], y["integrity"]) == (
        "y", "ob", "pass", True, "ok", True)  # fmt: skip
    skipped = PLAN.progress(_rows(c_applies=False), "a")[2]
    assert (skipped["state"], skipped["decision"], skipped["why_not"]) == (
        "not_applicable", "not_applicable", "no c here")  # fmt: skip


def test_a_failed_integrity_condition_blocks_the_phase_and_unknown_never_passes():
    out = PLAN.progress(_rows(y=failed("above the ceiling", questions=["q1"])), "b")
    assert out[1]["decision"] == "blocked" and out[1]["exit"][0]["evidence"] == {
        "questions": ["q1"]}  # fmt: skip
    out = PLAN.progress(_rows(x=unknown("nothing to read")), "a")
    assert out[0]["state"] == "in_progress" and out[0]["decision"] == "open"


def test_a_move_forward_carries_what_the_phases_it_leaves_did_not_meet():
    forward = PLAN.change(PLAN.progress(_rows(x=passed("ok")), "a"), "b")
    assert forward["back"] is False and forward["counts"] == {"n": 1} and forward["carried"] == []
    # a condition past the minimum left open is carried to the handoff as a limitation
    on = PLAN.change(PLAN.progress(_rows(x=passed("ok"), y=passed("ok")), "b"), "c")
    assert on["carried"] == ["Second: z holds (not met: not yet)"]
    # why it is left open, in the words of whoever moves on, past the minimum too
    said = PLAN.change(PLAN.progress(_rows(x=passed("ok"), y=passed("ok")), "b"), "c",
                       {"z": "nobody here can say"})  # fmt: skip
    assert said["carried"] == ["Second: z holds (left open: nobody here can say)"]
    # a phase that does not apply is passed over
    over = PLAN.change(PLAN.progress(_rows(x=passed("ok"), b_applies=False), "a"), "c")
    assert over["to"] == "c"


def test_a_condition_met_after_going_back_is_no_longer_carried():
    from logos_data.record import MemoryRecord

    record = MemoryRecord()
    ok = passed("ok")
    PLAN.move(record, PLAN.progress(_rows(x=ok), "a"), "b", by="ana", summary="a done")
    PLAN.move(record, PLAN.progress(_rows(x=ok, y=ok), "b"), "c", by="ana", summary="b done")
    assert PLAN.carried(record) == ["Second: z holds (not met: not yet)"]
    PLAN.move(record, PLAN.progress(_rows(x=ok, y=ok), "c"), "b", by="ana", summary="back",
              reason="z")  # fmt: skip
    assert PLAN.carried(record) == ["Second: z holds (not met: not yet)"]  # not fixed by it
    PLAN.move(record, PLAN.progress(_rows(x=ok, y=ok, z=ok), "b"), "c", by="ana", summary="z")
    assert PLAN.carried(record) == []


def test_a_minimum_may_be_left_open_never_an_integrity_one():
    from dataclasses import replace

    two = PLAN.phases[0]
    lenient = replace(PLAN, phases=(
        replace(two, exits=(*two.exits, Exit("v", "oa", "v holds", "make v", integrity=True,
                                              minimum=True))),
        *PLAN.phases[1:],
    ))  # fmt: skip
    rows = _rows()
    rows["a"] = Row({"x": NO, "v": passed("ok")}, True)
    out = lenient.progress(rows, "a")
    # no reason given: the record's own words go with it, and nothing is refused
    assert lenient.change(out, "b")["carried"] == ["First: x holds (left open: not yet)"]
    moved = lenient.change(out, "b", {"x": "the source is closed"})
    assert moved["carried"] == ["First: x holds (left open: the source is closed)"]
    rows["a"] = Row({"x": NO, "v": NO}, True)
    refusal = "cannot be left open, so do its work on the current version first: v"
    with pytest.raises(ValueError, match=refusal):
        lenient.change(lenient.progress(rows, "a"), "b", {"x": "a", "v": "b"})


def test_a_question_to_try_is_told_and_nothing_waits_for_it():
    from dataclasses import replace

    first = replace(PLAN.phases[0], ask="Which rows would tell the two apart?")
    plan = replace(PLAN, phases=(first, *PLAN.phases[1:]))
    rows = _rows(x=passed("ok"))
    assert first.ask in plan.to_try("a") and "skip" in plan.to_try("a")
    # moving on is the same with it and without it
    assert plan.change(plan.progress(rows, "a"), "b") == PLAN.change(PLAN.progress(rows, "a"), "b")
