import pytest

from logos_data.phase_plan import (
    GUIDE,
    Criterion,
    Exit,
    Output,
    Phase,
    PhasePlan,
    Roles,
    Row,
    check,
    failed,
    not_applicable,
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


def test_a_criterion_is_one_of_four_states_and_only_pass_or_na_is_met():
    assert passed("ok").met and not_applicable("not here").met
    assert not failed("no").met and not unknown("not known").met
    assert check(False, "y", "n", ids=["q1"]) == Criterion("fail", "n", {"ids": ["q1"]})
    with pytest.raises(ValueError, match="one of"):
        Criterion("maybe", "?")


def test_every_output_a_phase_owes_is_checked_by_an_exit_and_no_exit_checks_nothing():
    with pytest.raises(ValueError, match="no exit checks"):
        Phase("p", "P", "v", ROLES, (Output("o", "O", "w"),), ())
    with pytest.raises(ValueError, match="check no output"):
        Phase("p", "P", "v", ROLES, (), (Exit("e", "gone", "t", "h"),))
    Phase("p", "P", "v", ROLES, (Output("o", "O", "w", derived=True),), ())  # drawn by code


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


def test_the_states_read_as_one_line_of_steps():
    """A phase after the current one has not started, whatever code already found in it; a
    phase moved past is done, its decision saying what it left open."""
    out = PLAN.progress(_rows(x=passed("ok"), w=passed("found early")), "b")
    assert [p["state"] for p in out] == ["done", "in_progress", "not_started"]
    assert out[2]["decision"] == "complete"
    moved_past = PLAN.progress(_rows(x=passed("ok"), y=passed("ok")), "c")[1]
    assert (moved_past["state"], moved_past["decision"]) == ("done", "open")
    assert [p["ready"] for p in out] == [True, False, True]
    assert [c["minimum"] for c in out[1]["exit"]] == [True, False]


def test_a_failed_integrity_condition_blocks_the_phase_and_unknown_never_passes():
    out = PLAN.progress(_rows(y=failed("above the ceiling", questions=["q1"])), "b")
    assert out[1]["decision"] == "blocked" and out[1]["exit"][0]["evidence"] == {
        "questions": ["q1"]}  # fmt: skip
    out = PLAN.progress(_rows(x=unknown("nothing to read")), "a")
    assert out[0]["state"] == "in_progress" and out[0]["decision"] == "open"


def test_an_unknown_phase_is_refused():
    with pytest.raises(ValueError, match="no phase 'gone'"):
        PLAN.progress(_rows(), "gone")


def test_a_move_forward_carries_what_the_phases_it_leaves_did_not_meet():
    forward = PLAN.change(PLAN.progress(_rows(x=passed("ok")), "a"), "b")
    assert forward["back"] is False and forward["counts"] == {"n": 1} and forward["carried"] == []
    # a condition past the minimum left open is carried to the handoff as a limitation
    on = PLAN.change(PLAN.progress(_rows(x=passed("ok"), y=passed("ok")), "b"), "c")
    assert on["carried"] == ["Second: z holds (not met: not yet)"]
    # a phase that does not apply is passed over
    over = PLAN.change(PLAN.progress(_rows(x=passed("ok"), b_applies=False), "a"), "c")
    assert over["to"] == "c"


def test_a_phase_passed_over_leaves_its_open_conditions_with_the_handoff():
    from dataclasses import replace

    from logos_data.record import MemoryRecord

    lenient, record = replace(PLAN, open_with_reasons=True), MemoryRecord()
    rows = _rows(x=passed("ok"), y=passed("ok"))
    lenient.move(record, lenient.progress(rows, "a"), "c", by="ana", summary="on")
    assert lenient.current(record) == "c"
    assert lenient.carried(record) == ["Second: z holds (not met: not yet)"]
    # one of integrity is never passed over
    held = lenient.progress(_rows(x=passed("ok")), "a")
    with pytest.raises(ValueError, match="Second is not done: an integrity condition"):
        lenient.change(held, "c")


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


def test_going_back_is_always_allowed_and_carries_nothing():
    back = PLAN.change(PLAN.progress(_rows(), "c"), "a")
    assert back["back"] is True and back["carried"] == []
    assert back["open"] == ["Third: w holds (not met: not yet)"]
    with pytest.raises(ValueError, match="already"):
        PLAN.change(PLAN.progress(_rows(), "b"), "b")


def test_the_tools_of_another_phase_are_refused_with_the_phase_that_owns_them():
    at_a = PLAN.tools_refused("a")
    assert sorted(at_a) == ["tool_w", "tool_y"]
    assert "tool_y does the work of Second or Third; the study is in First" in at_a["tool_y"]
    assert sorted(PLAN.tools_refused("c")) == ["tool_x"]  # tool_y works in Second and Third


def test_a_phase_that_does_not_apply_carries_nothing_and_shows_no_work():
    done = passed("ok")
    out = PLAN.progress(_rows(x=done, y=done, z=done, c_applies=False), "c")
    assert PLAN.change(out, "a")["open"] == [] and out[2]["work"] == []


def test_the_agent_reads_the_phase_who_does_what_the_work_left_and_the_guide():
    work = [{"text": "do y", "tool": "tool_y", "ids": ["q1", "q2"]}]
    text = PLAN.now_text(PLAN.progress(_rows(work=work), "b"), open_before=["First: x holds"])
    lines = text.splitlines()
    for said in ("Second (b)", "in_progress", "decision blocked", "minimum open"):
        assert said in lines[0]  # where the study stands heads the text
    for said in ("worth b", "counts", "judges", "decides", "First: x holds", GUIDE):
        assert said in text
    # each output and each open condition is there with its state and what to do next
    (output,) = [line for line in lines if "Out B" in line]
    assert "open" in output
    (owed,) = [line for line in lines if "y holds" in line]
    assert "fail (minimum)" in owed and "make y" in owed
    (optional,) = [line for line in lines if "z holds" in line]
    assert "minimum" not in optional and "make z" in optional
    (left,) = [line for line in lines if "do y" in line]
    assert "q1" in left and "q2" in left and "tool_y" in left
    # the work of the other phases is not shown: the agent works on the current one only
    other = PLAN.now_text(PLAN.progress(_rows(work=work), "a"))
    assert "do y" not in other


def test_a_plan_that_allows_it_leaves_a_minimum_open_never_an_integrity_one():
    from dataclasses import replace

    lenient = replace(PLAN, open_with_reasons=True)
    two = PLAN.phases[0]
    lenient = replace(lenient, phases=(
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


def test_a_plan_with_no_empty_hands_on_that_a_phase_added_nothing():
    """39 moves of 40 runs were refused for it, and nothing it protects is an integrity rule."""
    from dataclasses import replace

    from logos_data.objects import Constraint
    from logos_data.record import MemoryRecord

    strict = replace(PLAN, no_empty=True)
    done = strict.progress(_rows(x=passed("ok")), "a")
    said = strict.change(done, "b", added=[])
    assert said["to"] == "b" and said["counts"]["added"] == 0
    assert any("added nothing" in line for line in said["carried"])
    held = strict.change(done, "b", added=["decision-1"])
    assert held["counts"]["added"] == 1 and "added nothing" not in str(held["carried"])
    assert "added nothing" not in str(PLAN.change(done, "b", added=[])["carried"])
    record = MemoryRecord()
    kept = record.append(Constraint(kind="kept", columns=["x"]))
    strict.move(record, done, "b", by="person:a", summary="kept x")
    assert strict.added(record) == [] and kept.id not in strict.added(record)
