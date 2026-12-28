"""When an Execution Workspace asks its assistant and its reviewer (``execution.initiative``)."""

from __future__ import annotations

from types import SimpleNamespace

from logos_execution.contents import review_rounds

from management.workspace.execution import initiative, service
from management.workspace.execution.initiative import due, readable, review_due, standing
from management.workspace.execution.service import State


def _state(**kw) -> State:
    family = SimpleNamespace(
        object_id="f", version=1, protocols={"d": None}, confirms=["d"],
        members=[{"design_id": "d", "member": "H1"}], parts=lambda d: ["development", "sealed"],
    )  # fmt: skip
    state = State(family, **kw)
    state.forks_needed = lambda: []  # type: ignore[method-assign]
    return state


FINISHED_RUN = {"result": {}, "job_id": "1"}
READING = {"seq": 10}


def _asked(*moments: str) -> list[dict]:
    on = {"developed": "f:1", "failed": "d on the development rows"}
    return [{"moment": m, "on": on.get(m, "10")} for m in moments]


def test_each_moment_is_asked_once():
    developed = {("d", "development"): FINISHED_RUN}
    assert due(_state()) is None  # nothing ran
    assert due(_state(done=developed)).key == "developed"
    assert due(_state(done=developed, asked=_asked("developed"))) is None
    assert due(_state(done=developed, running={("d", "sealed"): {}})) is None
    assert not readable(_state(done=developed))  # the confirmation is still to run
    both = developed | {("d", "sealed"): FINISHED_RUN}
    assert readable(_state(done=both, seal={}))
    assert due(_state(done=both, seal={}, reading=READING)).key == "read"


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


def test_the_person_hears_how_little_the_final_check_can_show_before_it_is_opened(monkeypatch):
    """The plan page said 8%; the step that opens the rows, once and for all, said nothing."""
    monkeypatch.setattr(initiative, "_results", lambda *_: True)
    state = _state(done={("d", "development"): FINISHED_RUN}, asked=_asked("developed"))
    monkeypatch.setattr(initiative, "review_due", lambda _: False)

    def said(adequate):
        state.family.protocols["d"] = SimpleNamespace(
            level="confirmation", strategy=SimpleNamespace(rows_used=120),
            diagnosis=SimpleNamespace(adequate=adequate, power_at_sesoi=0.08),
        )  # fmt: skip
        return standing(state, False).what

    assert "its 120 rows have a chance of about 8%" in said(False)
    assert "would not mean there is no difference" in said(False)
    assert "chance" not in said(True)


def test_a_run_that_fails_again_does_not_ask_again():
    failed = {("d", "development"): {"failure": "The run stopped: timeout.", "job_id": "1"}}
    found = due(_state(done=failed))
    assert found.key == "failed" and "timeout" in found.text
    again = {("d", "development"): {"failure": "The run stopped: timeout.", "job_id": "2"}}
    assert due(_state(done=again, asked=_asked("failed"))) is None
    nothing = {("d", "development"): {"failure": "No sandbox is available: start", "job_id": "3"}}
    assert due(_state(done=nothing)) is None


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


def test_the_drafts_and_the_conclusions_are_reviewed_once_each():
    read = _state(reading=READING)
    assert not review_due(read)  # the assistant has not worked on the reading yet
    read.asked = _asked("read")
    assert review_due(read)
    point = {"id": "12.1", "on": "H1", "text": "Too strong."}
    read.reviews = [{"stage": "drafts", "seq": 12, "points": [point]}]
    assert not review_due(read)
    assert "12.1, on H1: Too strong." in due(read).text
    read.asked = _asked("read", "reviewed")
    assert due(read) is None
    read.conclusions = {"H1": {"text": "x"}}
    assert review_due(read)
    read.reviews.append({"stage": "conclusions", "seq": 20, "points": [point]})
    assert not review_due(read) and due(read) is None  # the words are the researcher's to change


def test_a_scientific_draft_edit_invalidates_the_review_basis():
    state = _state(reading=READING, drafts={"H1": {"text": "Exploratory evidence."}})
    reviewed = state.basis()
    state.reviews.append({"state": "done", "basis": reviewed})
    assert state.basis() == reviewed
    state.drafts["H1"]["text"] = "Confirmed effect."
    assert state.basis() != reviewed


def test_review_status_distinguishes_previous_work_from_the_current_draft():
    state = _state(drafts={"H1": {"text": "First draft."}})
    state.reviews = [{"state": "done", "basis": state.basis()}]
    assert review_rounds(service.work(state))[0]["covers_current_work"] is True
    state.drafts["H1"]["text"] = "Revised draft."
    assert review_rounds(service.work(state))[0]["covers_current_work"] is False
    state.reviews.append({"state": "failed", "basis": state.basis()})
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

    given = [{"estimate": 1573.2, "interval": [1419.5, 1725.7], "alpha": 0.05}]
    assert numbers_not_given("Video sells for 1,573 more (95% 1,420 to 1,726).", given) == []
    assert numbers_not_given("Video sells for 2,850 more.", given) == ["2,850"]
