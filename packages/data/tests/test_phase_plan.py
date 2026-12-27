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
    na,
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
    assert passed("ok").met and na("not here").met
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


def test_a_move_forward_waits_for_the_minimum_and_goes_to_the_next_phase_only():
    with pytest.raises(ValueError, match="First is not done: its minimum is open: First: x holds"):
        PLAN.change(PLAN.progress(_rows(), "a"), "b")
    with pytest.raises(ValueError, match="in order: First goes on to Second next"):
        PLAN.change(PLAN.progress(_rows(x=passed("ok")), "a"), "c")
    forward = PLAN.change(PLAN.progress(_rows(x=passed("ok")), "a"), "b")
    assert forward["back"] is False and forward["counts"] == {"n": 1} and forward["carried"] == []
    # a condition past the minimum left open is carried to the handoff as a limitation
    on = PLAN.change(PLAN.progress(_rows(x=passed("ok"), y=passed("ok")), "b"), "c")
    assert on["carried"] == ["Second: z holds (fail: not yet)"]
    # a phase that does not apply is passed over
    over = PLAN.change(PLAN.progress(_rows(x=passed("ok"), b_applies=False), "a"), "c")
    assert over["to"] == "c"


def test_a_condition_met_after_going_back_is_no_longer_carried():
    from logos_data.record import MemoryRecord

    record = MemoryRecord()
    ok = passed("ok")
    PLAN.move(record, PLAN.progress(_rows(x=ok), "a"), "b", by="ana", summary="a done")
    PLAN.move(record, PLAN.progress(_rows(x=ok, y=ok), "b"), "c", by="ana", summary="b done")
    assert PLAN.carried(record) == ["Second: z holds (fail: not yet)"]
    PLAN.move(record, PLAN.progress(_rows(x=ok, y=ok), "c"), "b", by="ana", summary="back",
              reason="z")  # fmt: skip
    assert PLAN.carried(record) == ["Second: z holds (fail: not yet)"]  # going back fixes nothing
    PLAN.move(record, PLAN.progress(_rows(x=ok, y=ok, z=ok), "b"), "c", by="ana", summary="z")
    assert PLAN.carried(record) == []


def test_going_back_is_always_allowed_and_carries_nothing():
    back = PLAN.change(PLAN.progress(_rows(), "c"), "a")
    assert back["back"] is True and back["carried"] == []
    assert back["open"] == ["Third: w holds (fail: not yet)"]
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
    assert text.startswith(
        "## Current phase: 2 of 3, Second (b), in_progress, decision blocked, minimum open: "
        "finish it before the next phase"
    )
    assert "Why it matters: worth b" in text
    assert "Who does what: code counts; you judges; the researcher decides." in text
    assert "- Out B (open): holds b" in text and "- View (drawn by code): drawn" in text
    assert "- fail (minimum): y holds (not yet); next: make y" in text
    assert "- fail: z holds (not yet); next: make z" in text
    assert "Work left in this phase (worked out by code):\n- do y [q1, q2] -> tool_y" in text
    assert "Open from earlier phases: First: x holds" in text
    assert "The phases, in order: 1. First (a, done), 2. Second (b, in_progress), 3. Third" in text
    assert text.endswith(GUIDE)
    # the work of the other phases is not shown: the agent works on the current one only
    other = PLAN.now_text(PLAN.progress(_rows(work=work), "a"))
    assert "do y" not in other


def test_a_plan_that_allows_it_leaves_a_minimum_open_with_a_reason_never_an_integrity_one():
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
    with pytest.raises(ValueError, match="reason for each condition.*x"):
        lenient.change(out, "b")
    with pytest.raises(ValueError, match="minimum is open"):
        PLAN.change(PLAN.progress(_rows(), "a"), "b", {"x": "tried"})  # not in a strict plan
    moved = lenient.change(out, "b", {"x": "the source is closed"})
    assert moved["carried"] == ["First: x holds (left open: the source is closed)"]
    rows["a"] = Row({"x": NO, "v": NO}, True)
    needed = "integrity condition cannot be left open, so do its work on the current version"
    with pytest.raises(ValueError, match=f"{needed} first: v"):
        lenient.change(lenient.progress(rows, "a"), "b", {"x": "a", "v": "b"})


def test_a_plan_with_no_empty_leaves_no_phase_forward_until_it_added_something():
    from dataclasses import replace

    from logos_data.objects import Constraint
    from logos_data.record import MemoryRecord

    strict = replace(PLAN, no_empty=True)
    done = strict.progress(_rows(x=passed("ok")), "a")
    with pytest.raises(ValueError, match="added nothing"):
        strict.change(done, "b", added=[])
    assert strict.change(done, "b", added=["decision-1"])["counts"]["added"] == 1
    assert PLAN.change(done, "b", added=[])["to"] == "b"  # a plan without it is unchanged
    record = MemoryRecord()
    with pytest.raises(ValueError, match="added nothing"):
        strict.move(record, done, "b", by="person:a", summary="nothing")
    kept = record.append(Constraint(kind="kept", columns=["x"]))
    strict.move(record, done, "b", by="person:a", summary="kept x")
    assert strict.added(record) == [] and kept.id not in strict.added(record)
    with pytest.raises(ValueError, match="added nothing"):  # the next phase starts empty
        strict.change(strict.progress(_rows(x=passed("ok"), y=passed("ok")), "b"), "c",
                      added=strict.added(record))  # fmt: skip


def test_an_open_condition_names_the_ids_it_waits_on():
    """Live run C01: the agent knew two patterns were still pending but not which, and stopped:
    the condition now names them."""
    pending = Criterion(
        "unknown", "2 patterns still pending", {"patterns": ["pattern-a", "pattern-b"]}
    )
    text = PLAN.now_text(PLAN.progress(_rows(y=pending), "b"))
    assert "next: make y; ids: pattern-a, pattern-b" in text
    done = PLAN.now_text(PLAN.progress(_rows(y=passed("ok")), "b"))
    assert "ids:" not in done.split("y holds")[1].split("\n")[0]
