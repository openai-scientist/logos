"""When an Execution Workspace asks its assistant and its reviewer (``execution.initiative``)."""

from __future__ import annotations

from types import SimpleNamespace

from management.workspace.execution.initiative import due, readable, review_due
from management.workspace.execution.service import State


def _state(**kw) -> State:
    family = SimpleNamespace(
        object_id="f", version=1, protocols={"d": None}, confirms=["d"],
        members=[{"member": "H1"}], parts=lambda d: ["development", "sealed"],
    )  # fmt: skip
    state = State(family, **kw)
    state.forks_needed = lambda: []  # type: ignore[method-assign]
    return state


RAN = {"result": {}, "job_id": "1"}
READING = {"seq": 10}


def _asked(*moments: str) -> list[dict]:
    on = {"developed": "f:1", "failed": "d on the development rows"}
    return [{"moment": m, "on": on.get(m, "10")} for m in moments]


def test_each_moment_is_asked_once():
    developed = {("d", "development"): RAN}
    assert due(_state()) is None  # nothing ran
    assert due(_state(done=developed)).key == "developed"
    assert due(_state(done=developed, asked=_asked("developed"))) is None
    assert due(_state(done=developed, running={("d", "sealed"): {}})) is None
    assert not readable(_state(done=developed))  # the confirmation is still to run
    both = developed | {("d", "sealed"): RAN}
    assert readable(_state(done=both, seal={}))
    assert due(_state(done=both, seal={}, reading=READING)).key == "read"


def test_a_run_that_fails_again_does_not_ask_again():
    failed = {("d", "development"): {"failure": "The run stopped: timeout.", "job_id": "1"}}
    found = due(_state(done=failed))
    assert found.key == "failed" and "timeout" in found.text
    again = {("d", "development"): {"failure": "The run stopped: timeout.", "job_id": "2"}}
    assert due(_state(done=again, asked=_asked("failed"))) is None
    nothing = {("d", "development"): {"failure": "No sandbox is available: start", "job_id": "3"}}
    assert due(_state(done=nothing)) is None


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


def test_models_that_do_not_beat_a_constant_are_the_first_thing_the_assistant_is_told():
    """I08: both models ranked at chance on the development rows, and the assistant went on to
    read the difference between them."""

    def skill(config: str, low: float) -> dict:
        return {"config": config, "name": config, "metric": "roc_auc", "value": 0.51,
                "floor": 0.5, "gain": 0.01, "low": low, "high": 0.2, "better": 3,
                "folds": 5}  # fmt: skip

    def result(low: float) -> dict:
        evidence = {"method": "corrected_resampled_t", "estimate": 0.0, "se": 0.01, "df": 4,
                    "n": 5, "values": [0.0] * 5}  # fmt: skip
        return {
            "design": "d", "member": "H1", "part": "development", "question_type": "predict",
            "items": [{"key": "C2-C1", "kind": "comparison", "metric": "roc_auc",
                       "compared": "C2", "reference": "C1", "label": "x", "evidence": evidence}],
            "skill": [skill("C1", low), skill("C2", low)], "rows": 100,
        }  # fmt: skip

    def state(low: float) -> State:
        made = _state(done={("d", "development"): {"result": result(low), "job_id": "1"}})
        made.family.member = lambda d: {"member": "H1"}
        return made

    told = due(state(-0.05)).text
    assert "H1 on the development rows" in told and "do not predict here" in told
    assert "First of all" not in due(state(0.02)).text  # both beat it: nothing to add
