"""When an Execution Workspace asks its assistant and its reviewer (``execution.initiative``)."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

import pytest
from sqlalchemy.exc import OperationalError

from management.core.errors import APIError
from management.workspace.execution import critic, initiative, service, tools
from management.workspace.execution.initiative import due, standing
from management.workspace.execution.service import State
from management.workspace.opened import Opened
from management.workspace.run_scope import requested_run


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


async def test_a_step_cut_off_by_the_database_is_done_again(monkeypatch):
    tried = []

    async def step(*_args):
        tried.append(1)
        if len(tried) < 3:
            raise OperationalError("select", {}, Exception("connection reset"))

    monkeypatch.setattr(initiative, "_step", step)
    monkeypatch.setattr(initiative, "DATABASE_LOST", (0, 0))
    here = uuid4()
    token = requested_run.set((here, "run"))
    try:
        initiative.go_on(None, here, uuid4())
        await initiative.quiet(None, here)
    finally:
        requested_run.reset(token)
    assert len(tried) == 3


def test_a_conclusion_on_a_draft_corrected_after_the_review_was_not_reviewed():
    """The review kept which draft it read; the latest one is another."""
    rows = [
        _row(1, service.DRAFTED, member="H1", text="It is higher."),
        _row(2, service.CRITIQUE, state="done", points=[], conclusions={}, drafts={"H1": 1}),
        _row(3, service.DRAFTED, member="H1", text="It may be higher."),
    ]
    held = _folded(rows)
    assert held.rewritten({"H1": {"seq": 4, "text": "It is higher. "}}) == []
    assert held.rewritten({"H1": {"seq": 4, "text": "It may be higher."}}) == ["H1"]
    assert held.rewritten({"H1": {"seq": 4, "text": "My own words."}}) == ["H1"]


async def test_the_person_is_asked_to_conclude_when_the_review_cannot_run(monkeypatch):
    """The provider refused the review: it stayed due, and nobody was asked for anything."""
    drafts = {"H1": {"seq": 11, "text": "It is higher."}}
    state = _state(reading=READING, drafts=drafts, changes=[(10, "read")],
                   asked=_asked("developed", "read"), done={("d", "development"): FINISHED_RUN},
                   seal={"seq": 9})  # fmt: skip
    assert initiative.review_due(state) and standing(state, False) is None

    async def refused(*_args, **_kwargs):
        raise APIError(503, "MODEL_UNAVAILABLE", "The provider is down")

    async def given(value=None):
        return value

    async def save(_app, _workspace, _actor, made):
        state.reviews.append(made | {"seq": 12})
        return made

    @asynccontextmanager
    async def reads(*_):
        yield None

    reviewer = SimpleNamespace(name="other", why=None, model=object(), settings=None)
    monkeypatch.setattr(critic, "critic_of", lambda *_: given(reviewer))
    monkeypatch.setattr(critic, "study_reads", reads)
    monkeypatch.setattr(critic.runs, "may_work", lambda *_: given())
    monkeypatch.setattr(critic.service, "state_of", lambda *_: given(state))
    monkeypatch.setattr(critic.reviews, "run", refused)
    monkeypatch.setattr(critic, "_save", save)
    state.family.ref = "f"
    made = await critic.review(None, SimpleNamespace(id=uuid4()), user_id=uuid4(), by_code=True)
    assert made["state"] == "failed" and "provider is down" in made["reason"]
    assert "approve the drafted conclusion" in standing(state, False).what
