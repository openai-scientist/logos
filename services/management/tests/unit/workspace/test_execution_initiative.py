"""When an Execution Workspace asks its assistant and its reviewer (``execution.initiative``)."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

import pytest
from logos_data.review import Point
from logos_execution.contents import review_rounds

from management.workspace.execution import initiative, service, tools
from management.workspace.execution.initiative import due, readable, review_due, standing
from management.workspace.execution.service import State
from management.workspace.opened import Opened


def _state(**kw) -> State:
    family = SimpleNamespace(
        object_id="f", version=1, data={}, protocols={"d": None}, confirms=["d"],
        members=[{"design_id": "d", "member": "H1"}], main=("H1",),
        parts=lambda d: ["development", "sealed"], name=str,
    )  # fmt: skip
    state = State(family, **kw)
    state.forks_needed = lambda: []  # type: ignore[method-assign]
    return state


def _row(seq: int, kind: str, **payload) -> SimpleNamespace:
    return SimpleNamespace(
        seq=seq, kind=kind, payload=payload | {"family": "f"}, object_kind=None,
        actor_kind="agent", created_at=datetime.now(UTC),
    )  # fmt: skip


def _folded(rows: list) -> State:
    """The state the record gives, without a database."""

    async def given(value):
        return value

    db = SimpleNamespace(scalars=lambda _query: given(rows))
    family = SimpleNamespace(ref="f", main=("H1",), data={}, protocols={})
    with (
        patch.object(service, "family_of", lambda *_: given(family)),
        patch.object(service.requests, "sent_by", lambda *_: given({})),
    ):
        return asyncio.run(service.state_of(db, SimpleNamespace(id=uuid4())))


FINISHED_RUN = {"result": {}, "job_id": "1"}
READING = {"seq": 10}


def _asked(*moments: str) -> list[dict]:
    on = {"developed": "f:1", "failed": "d on the development rows"}
    return [{"moment": m, "on": on.get(m, "10")} for m in moments]


def test_each_moment_is_asked_once(monkeypatch):
    monkeypatch.setattr(State, "seal_warnings", lambda _: [])
    developed = {("d", "development"): FINISHED_RUN}
    assert due(_state()) is None  # nothing ran
    assert due(_state(done=developed)).key == "developed"
    assert due(_state(done=developed, asked=_asked("developed"))) is None
    assert due(_state(done=developed, running={("d", "sealed"): {}})) is None
    assert not readable(_state(done=developed))  # the confirmation is still to run
    both = developed | {("d", "sealed"): FINISHED_RUN}
    assert readable(_state(done=both, seal={}))
    assert due(_state(done=both, seal={}, reading=READING)).key == "read"


def test_a_conclusion_rewritten_while_the_review_ran_is_not_reviewed():
    """The review read record 12 and ended at 20; the conclusion was written again at 15."""

    def rewritten(seq, **review):
        last = {"read_to": 11, "seq": 20, "state": "done", **review}
        state = _state(changes=[(11, "read")], reviews=[last])
        state.initial = {"H1": {"text": "It holds.", "seq": seq}}
        return service.work(state).rewritten

    assert rewritten(15, conclusions={"H1": 12}) == ["H1"]
    assert rewritten(12, conclusions={"H1": 12}) == []
    assert (rewritten(15), rewritten(21)) == ([], ["H1"])  # an older review kept no versions


def test_numbers_that_do_not_agree_are_looked_into_first():
    def row(part, low, high, fragile=()):
        return {"key": f"d/{part}/E1", "design": "d", "item": "E1", "part": part,
                "fragile": list(fragile), "decision": {"interval": [low, high]}}  # fmt: skip

    def asked(rows, **sealed):
        done = {("d", "development"): FINISHED_RUN, ("d", "sealed"): FINISHED_RUN | sealed}
        return due(_state(done=done, seal={}, reading=READING | {"readings": rows})).text

    first = row("development", 0.0, 1.0)
    assert "do not agree" not in asked([first, row("sealed", 0.5, 2.0)])
    assert "does not meet that of the first look" in asked([first, row("sealed", 1.5, 2.0)])
    other = "By category: no difference"
    assert other in asked([row("sealed", 1, 2, [other])])
    apart = asked([first], recount={"state": "mismatch", "why": "0.2 against 0.4"})
    assert "0.2 against 0.4" in apart and "the level stays as read" in apart


def test_the_person_hears_what_the_final_check_can_show_before_it_is_opened(monkeypatch):
    """The plan page said 8%; the step that opens the rows, once and for all, said nothing."""
    monkeypatch.setattr(State, "seal_warnings", lambda _: [])
    monkeypatch.setattr(initiative, "_results", lambda *_: True)
    state = _state(done={("d", "development"): FINISHED_RUN}, asked=_asked("developed"))
    monkeypatch.setattr(initiative, "review_due", lambda _: False)

    def said(power):
        state.family.protocols["d"] = SimpleNamespace(
            level="confirmation", strategy=SimpleNamespace(rows_used=120),
            diagnosis=SimpleNamespace(power_at_sesoi=power),
        )  # fmt: skip
        return standing(state, False).what

    assert "its 120 rows have a chance of about 8%" in said(0.08)
    assert "would not mean there is no difference" in said(0.08)
    assert "a chance of about 95%" in said(0.95) and "chance" not in said(None)


ITEM = {"key": "C2-C1", "kind": "comparison", "metric": "roc_auc", "label": "C2 minus C1",
        "evidence": {"method": "spread", "estimate": 0.1, "n": 5}}  # fmt: skip
RESULT = {"design": "d", "member": "H1", "part": "development", "question_type": "compare_methods",
          "items": [ITEM], "rows": 100}  # fmt: skip


def _agreed(result=None, final_check="Then it checks once more.", **kw) -> State:
    """A plan approved with its final check, its first look in: ``result`` is what differs."""
    run = {"job_id": "1", "check": {"status": "passed"}, "result": RESULT, "sealed_units": 500}
    state = _state(done={("d", "development"): run | (result or {})}, asked=_asked("developed"),
                   **kw)  # fmt: skip
    state.family.members = [{"design_id": "d", "member": "H1", "final_check": final_check}]
    state.family.protocols = {"d": SimpleNamespace(
        level="confirmation", diagnosis=None, standard="ed-1.2", question_type="compare_methods",
        analysis=SimpleNamespace(primary_metric="roc_auc", rule=SimpleNamespace(sesoi=0.02)),
    )}  # fmt: skip
    return state


@pytest.mark.parametrize(("state", "why"), [
    ({"final_check": None}, "does not show that you saw"),
    ({"initial": {"H1": {}}}, "already concluded"),
    ({"data": "withdrawn"}, "withdrawn"),
    ({"data": "superseded"}, "newer data"),
    ({"opened": Opened(None, same_split=True)}, "no longer unseen"),
    ({"deviations": [SimpleNamespace(changes_test=True)]}, "changed after you approved"),
    ({"requests": [{"request_id": "r"}], "asked_state": {"r": "waiting"}}, "no answer yet"),
    ({"requests": [{"request_id": "r"}], "asked_state": {"r": "done"}}, "changed something"),
    ({"result": {"check": {"status": "failed"}}}, "did not end as planned"),
    ({"result": {"recount": {"state": "mismatch"}}}, "did not end as planned"),
    ({"result": {"result": RESULT | {"not_computed": ["one fold"]}}}, "did not end as planned"),
    ({"result": {"result": RESULT | {"items": []}}}, "did not end as planned"),
    ({"result": {"sealed_units": 2}}, "unable to settle"),
])  # fmt: skip
def test_the_person_is_asked_where_their_approval_no_longer_covers_the_final_check(state, why):
    covered = _agreed()
    assert covered.asks_first is None and "execution_final_check" in tools._next(covered)
    assert "the assistant did not start it" in standing(covered, False).what
    # nobody was asked, for want of a model or of budget: the button and its reason still stand
    waits = _agreed()
    waits.asked = []
    assert due(waits).key == "developed" and standing(waits, False).answer
    waits.stopped = waits.halted = True
    assert "you stopped the assistant" in standing(waits, False).what
    waits.halted = False  # they did something here since
    assert "did not start it" in standing(waits, False).what
    assert "pressed Stop" in due(waits).text and "pressed Stop" in tools._next(waits)
    made = _agreed(**state)
    assert why in made.asks_first and why in standing(made, False).what
    assert "The researcher decides" in tools._next(made)


def test_rows_other_work_opened_are_not_said_to_be_closed(monkeypatch):
    """After an opening elsewhere the study still said they were closed, and what they confirm."""
    monkeypatch.setattr(initiative, "_results", lambda *_: True)
    state = _state(done={("d", "development"): FINISHED_RUN}, opened=Opened(None, same_split=True))
    monkeypatch.setattr(State, "seal_warnings", lambda _: [])
    state.asked = _asked("developed")
    state.family.protocols = {}
    texts = [standing(state, False).next, tools._next(state)]
    state.asked = []
    for text in [*texts, due(state).text]:
        assert "already opened in this project" in text and "are still closed" not in text
    # some of them, under another split: said so, never that this study's own rows were all opened
    state.opened = Opened(12, same_split=False)
    assert "12 of these rows were opened under another split" in due(state).text
    state.opened = None
    assert "are still closed" in due(state).text


def test_a_run_that_fails_again_does_not_ask_again():
    failed = {("d", "development"): {"failure": "The run stopped: timeout.", "job_id": "1"}}
    found = due(_state(done=failed))
    assert found.key == "failed" and "timeout" in found.text
    again = {("d", "development"): {"failure": "The run stopped: timeout.", "job_id": "2"}}
    assert due(_state(done=again, asked=_asked("failed"))) is None
    nothing = {("d", "development"): {"failure": "No sandbox is available: start", "job_id": "3"}}
    assert due(_state(done=nothing)) is None


def test_a_final_check_that_failed_asks_for_a_conclusion_whatever_was_said_first():
    done = {("d", "development"): FINISHED_RUN, ("d", "sealed"): {"failure": "timeout"}}
    state = _state(done=done, seal={}, initial={"H1": {}})
    assert standing(state, False).answer[1]["part"] == "conclusions"


def test_what_ends_after_its_run_is_said_to_wait_unread():
    going = _state(running={("d", "sealed"): {}}, seal={})
    assert "unread" in standing(going, False, over=True).next
    done = {("d", "development"): FINISHED_RUN, ("d", "sealed"): FINISHED_RUN}
    waits = standing(_state(done=done, seal={}), False, over=True)
    assert "read the results" in waits.what and waits.answer == [{"by": "message"}]
    # they concluded: nobody reviews it by itself any more, so the package is what is left
    first = _state(done={("d", "development"): FINISHED_RUN}, initial={"H1": {}})
    read = _state(done=done, seal={}, reading=READING, conclusions={"H1": {}})
    for state in (first, read):
        assert standing(state, False, over=True).answer == [{"by": "screen", "part": "package"}]


def test_a_run_looked_into_once_and_still_without_a_number_does_not_keep_the_study_open():
    stopped = {"failure": "The run stopped: timeout.", "job_id": "2"}
    done = {("d", "development"): FINISHED_RUN, ("d", "sealed"): stopped}
    asked = [{"moment": "failed", "on": "d on the sealed rows"}]
    assert not readable(_state(done=done, seal={}))  # the assistant looks for the cause first
    assert readable(_state(done=done, seal={}, asked=asked))
    # with the sealed rows closed, the report rests on why the development run gave none
    first = _state(done={("d", "development"): stopped})
    assert service.standing(first)["readings"] == []
    assert "timeout" in service.standing(first)["not_computed"][0]
    assert service.standing(_state()) is None


def test_the_work_is_reviewed_once_after_the_conclusions_and_corrected():
    read = _state(reading=READING, asked=_asked("read"), changes=[(10, "read")])
    assert not review_due(read)  # the researcher has not concluded yet
    read.conclusions = {"H1": {"text": "x"}}
    assert review_due(read)
    fix = Point("12.1", "Too strong.", where="H1", important=True)
    limit = Point("12.2", "One site only.", where="d")
    read.reviews = [{"state": "done", "seq": 12, "read_to": 10, "points": ["12.1", "12.2"]}]
    read.points = {"12.1": fix, "12.2": limit}
    assert not review_due(read)
    asked = due(read)
    assert asked.key == "reviewed" and "12.1, on H1: Too strong." in asked.text
    assert "One site only." not in asked.text  # minor: nobody answers it
    read.points["12.1"] = replace(fix, answer="fixed", reason="A weaker draft waits.")
    assert due(read) is None and not review_due(read)  # a correction is not read again
    read.changes.append((20, "a deviation"))
    assert review_due(read)


def test_only_the_reviewer_closes_a_point_and_an_old_record_does_not_say_how_it_was_handled():
    """A draft that named a point made it settled, whatever the draft said."""
    old = {"on": "H1", "text": "Too strong.", "evidence": ["f1"], "asks": "correct"}
    rows = [
        _row(1, service.CRITIQUE, state="done", points=[old, old | {"asks": "limit"}]),
        _row(2, service.DRAFTED, member="H1", text="Weaker.", answers=["1.1"]),
    ]
    held = _folded(rows).points
    assert "how it was handled is not known" in held["1.1"].stands and not held["1.1"].closed
    assert held["1.2"].level == "minor"
    rows.append(_row(3, service.ANSWERED, point="1.1", answer="fixed", reason="It says may."))
    held = _folded(rows).points
    assert held["1.1"].stands.endswith("It says may; nobody checked it again")
    read = {"answer": "fixed", "reason": "It says may.", "why": "It still says does."}
    rows.append(_row(5, service.CRITIQUE, state="done", checks={"1.1": read | {"closed": False}}))
    held = _folded(rows).points
    assert held["1.1"].asks and "still says does" in held["1.1"].stands
    # an answer given while the reviewer read is one it has not read
    rows.insert(3, _row(4, service.ANSWERED, point="1.1", answer="limit", reason="One site."))
    assert _folded(rows).points["1.1"].closed is None


def test_a_review_covers_the_work_until_its_main_part_changes():
    state = _state(drafts={"H1": {"text": "First draft."}}, changes=[(5, "read")])
    state.reviews = [{"state": "done", "read_to": 5}]
    assert review_rounds(service.work(state))[0]["covers_current_work"] is True
    state.drafts["H1"]["text"] = "Revised draft."
    assert review_rounds(service.work(state))[0]["covers_current_work"] is True
    state.changes.append((9, "a deviation"))
    assert review_rounds(service.work(state))[0]["covers_current_work"] is False
    state.reviews.append({"state": "failed", "read_to": 9})
    assert review_rounds(service.work(state))[1]["covers_current_work"] is False


def test_execution_coverage_keeps_partition_sizes_separate_from_sandbox_input():
    partition = {"development_rows": 32_950, "sealed_rows": 8_238}
    dev = {"result": {"items": []}, "data": {**partition, "rows": 32_950}, "seq": 7}
    sealed = {
        "result": {"items": [{}]},
        "data": {**partition, "rows": 41_188},
        "seq": 9,
        "check": {"status": "passed"},
    }
    state = _state(done={("d", "development"): dev, ("d", "sealed"): sealed})
    development, confirmation = service.run_coverage(state)
    assert development["scope_rows"] == 32_950
    assert confirmation["scope_rows"] == 8_238
    assert confirmation["sandbox_rows"] == confirmation["version_rows"] == 41_188
    assert confirmation["record_seq"] == 9 and confirmation["code_check"] == "passed"
    assert development["result_items"] == 0 and development["code_check"] is None


def test_execution_coverage_does_not_infer_unrecorded_work_or_row_counts():
    state = _state(done={("d", "development"): {"failure": "timed out", "data": {"rows": 99}}})
    failed, pending = service.run_coverage(state)
    assert failed["status"] == "failed" and failed["result_items"] is None
    assert failed["scope_rows"] is failed["version_rows"] is None
    assert pending["status"] == "not_run" and pending["record_seq"] is None
    state.running[("d", "sealed")] = {"seq": 8}
    assert service.run_coverage(state)[1]["status"] == "running"
    state.interrupted[("d", "sealed")] = state.running.pop(("d", "sealed"))
    assert service.run_coverage(state)[1]["status"] == "interrupted"


def test_an_analysis_after_a_result_was_shown_is_not_blind():
    """A figure or a frozen estimate shown before the reading counts as seeing the results."""
    from logos_execution.contents import Work, explorations

    folds = {"key": "folds", "state": "delivered", "rows": [{"fold": 1, "difference": 0.1}]}
    flow = {"key": "flow", "state": "delivered", "rows": [{"step": "version", "rows": 10}]}
    assert service.shows_results("figures", [folds])
    assert service.shows_results("figures", folds)
    assert service.shows_results("results", [{"estimate": 0.1}])
    # the rows a run read, the data and the plan are not its result
    assert not service.shows_results("figures", [flow])
    assert not service.shows_results("figures", [{**folds, "state": "not_delivered"}])
    for part in ("data", "question", "designs", "promises", "limitations", "explorations"):
        assert not service.shows_results(part, {"rows": 10, "estimate": 0.1})
    assert not service.shows_results("results", [])
    assert service.first_seen(_state()) is None
    assert service.first_seen(_state(reading=READING)) == 10
    seen = _state(reading=READING, seen=5)
    assert service.first_seen(seen) == 5
    work = Work(protocols={}, members={"d": "H1"}, runs={}, readings=[],
                analyses=[{"seq": 7, "design": "d", "part": "development"}],
                seen_at=service.first_seen(seen))  # fmt: skip
    assert explorations(work)["analyses"][0]["after_the_reading"] is True


def test_the_out_of_fold_predictions_are_results_and_an_overview_of_runs_shows_them():
    """Reading the runs' out-of-fold predictions sees their result; an overview shows a result
    once a run froze one, and not before."""
    from management.workspace.execution.analyse import reads_the_runs
    from management.workspace.execution.results import from_runs, results

    assert reads_the_runs("p = folds('C2')\nprint(p.head())")
    assert reads_the_runs("x = folds (cfg)")
    assert not reads_the_runs("for fold in range(5):\n    my_folds = fold")
    found = {"designs": [{"design": "d", "member": "H1"}], "trace": {"family": None}}
    run = {
        "seq": 3,
        "kind": "execution.run_done",
        "payload": {
            "design": "d",
            "part": "development",
            "family": None,
            "result": {
                "items": [
                    {"key": "C2-C1", "evidence": {"estimate": 0.1, "values": [0.1, 0.2, 0.0]}}
                ],
                "arms": [],
            },
            "shown": {"rows": {"flow": [{"step": "version", "rows": 9}]}},
        },
    }
    before = results(found, [])["overview"]
    assert not from_runs(before)
    assert from_runs(results(found, [run])["overview"])
    only_rows = {**run, "payload": {**run["payload"], "result": {"items": [], "arms": []}}}
    assert not from_runs(results(found, [only_rows])["overview"])


def test_a_check_two_computations_disagree_on_counts_for_neither_side(monkeypatch):
    from logos_execution.forks import ForkReading

    read = [ForkReading(design="d", member="H1", part="sealed", fork=k, name=k, kind="run",
                        holds=False) for k in ("x", "y")]  # fmt: skip
    monkeypatch.setattr(service, "read_forks", lambda *_, **__: list(read))
    monkeypatch.setattr("logos_execution.family._alpha", lambda _: 0.05)
    state = _state()
    state.forks = {
        ("d", "sealed", "x"): {"recount": {"state": "mismatch", "why": "0.2 against 0.4"}},
        ("d", "sealed", "y"): {"recount": {"state": "match"}},
    }
    result = SimpleNamespace(part="sealed", member="H1")
    member = SimpleNamespace(design="d", protocol=None, result=result)
    x, y = service._fork_readings(state, [member], [])
    assert x.holds is None and "0.2 against 0.4" in x.why
    assert y.holds is False


def test_the_numbers_of_a_conclusion_are_held_against_the_results():
    from management.workspace.show import numbers_not_given

    alone = {"readings": [{"decision": {"alpha": 0.05, "read_with": []}}]}
    given = [service._levels(alone), {"estimate": 1573.2, "interval": [1419.5, 1725.7]}]
    assert numbers_not_given("Video sells for 1,573 more (95% 1,420 to 1,726).", given) == []
    assert numbers_not_given("Video sells for 2,850 more.", given) == ["2,850"]
    # the range printed for two results read together
    pair = {"readings": [{"decision": {"alpha": 0.05, "read_with": ["d/sealed/E2"]}}]}
    said = "The 97.5% range is above zero."
    assert numbers_not_given(said, given) == ["97.5%"]
    assert numbers_not_given(said, [service._levels(pair), *given]) == []
    assert numbers_not_given("Read with a 95% range.", {"alpha": 0.05}) == []  # a plan's level
    share = [{"estimate": -0.0643}]
    assert numbers_not_given("The change is -6.4 points.", share) == []
    assert numbers_not_given("The change is -7.4 points.", share) == ["-7.4"]


def test_the_persons_own_numbers_and_the_plans_are_not_marked_in_their_conclusion():
    plan = SimpleNamespace(
        analysis=SimpleNamespace(rule=SimpleNamespace(said=lambda: "at least 5")),
        model_dump=lambda **_: {"question": {"text": "Do 360-degree videos of 2010 sell?"}},
    )
    state = SimpleNamespace(
        reading={"readings": []},
        done={},
        forks={},
        analyses=[],
        working=None,
        family=SimpleNamespace(protocols={"d": plan}, confirms=[]),
    )
    text = "The 360-degree videos of 2010 do not earn my $250 back, they lose 77."
    said = ["A video costs me $250"]
    assert service.numbers_not_shown(state, text, said) == ["77"]


def test_a_study_less_sensitive_than_planned_is_told_with_its_numbers():
    """Its takeaway read a field the rows of the analysis did not hold, and only its failure was
    told: "could not be made" on two of four stored studies."""
    from management.workspace.execution.results import results

    found = {
        "designs": [{"design": "d", "member": "H1", "rule": {"smallest_difference": 250.0},
                     "estimand": {"measure": "risk_difference"},
                     "diagnosis": {"se": 0.01, "power_at_sesoi": 0.9}}],
        "results": [{"key": "d/development/E1", "design": "d", "member": "H1",
                     "part": "development", "estimate": 0.1,
                     "sensitivity": {"se": 0.05, "power": 0.06, "true_difference": 0.02}}],
    }  # fmt: skip
    made = results(found, [])["overview"]
    assert made["failed"] == []
    [told] = [t["text"] for t in made["takeaways"] if "standard error" in t["text"]]
    assert "of 1 percentage points and power 90% at 2 percentage points" in told
    assert "measured a standard error of 5 percentage points (5.0 times that)" in told


def test_the_value_of_every_fold_is_told_and_each_answer_keeps_its_own_level():
    from management.workspace.execution.results import results

    folds = [{"result": "d/development/C2-C1", "fold": i, "difference": v}
             for i, v in enumerate((0.06, 0.05, -0.04), start=1)]  # fmt: skip
    answers = [{"member": m, "design": "d", "answer": "yes", "level": level, "results": []}
               for m, level in (("H1", "confirmation"), ("H2", "exploration"))]  # fmt: skip
    found = {
        "designs": [{"design": "d", "member": "H1"}], "answers": answers,
        "figures": [{"key": "folds", "id": "f", "design": "d", "state": "delivered",
                     "rows": folds}],
    }  # fmt: skip
    made = results(found, [])["overview"]
    assert made["failed"] == []
    [told] = [t for t in made["takeaways"] if t["text"].startswith("Fold by fold")]
    assert told["text"] == "Fold by fold: 2 of 3 parts higher, 1 lower: 0.06, 0.05, -0.04."
    assert told["text"] in [t["text"] for t in made["first_screen"]["most_important"]]
    assert made["headline"]["level"] is None
    assert [a["level"] for a in made["headline"]["answers"]] == ["confirmation", "exploration"]
    alone = results(found | {"answers": answers[:1]}, [])["overview"]
    assert alone["headline"]["level"] == "confirmation"
