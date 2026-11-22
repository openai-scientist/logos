"""The lock waits for three things only: an estimand of each hypothesis, a program the registry
accepts with a golden output on the twin, and the researcher's approval with a teach-back
sentence. Every other part the plan lacks is a gap it states."""

from logos_contract.actions import CATALOGUE, ActionGroup
from logos_engine.harness import bound_workspace

from logos_experiment_design.plan import assemble
from logos_experiment_design.tools.lock import LOCK_PLAN, TEACH_BACK_MISSING, lock_refusal
from logos_experiment_design.workspace import mapping, put
from tests.support import world

QUESTIONS = ("prior_knowledge", "premortem")


def _missing_parts(tmp_path):
    """The design as code built it, with no protocol for H1, no forecast and no question of the
    researcher put."""
    ctx, ws = world.world(tmp_path)
    world.build(ctx, ws)
    with bound_workspace(ws):
        put(ws, "protocols", {k: v for k, v in mapping(ws, "protocols").items() if k != "H1"})
    assert not mapping(ws, "forecasts")
    assert all(ws.get(key) is None for key in QUESTIONS)
    return ctx, ws


def _gaps(ws):
    with bound_workspace(ws):
        return {(g["kind"], g["field"]) for g in assemble(ws).open_gaps}


def test_a_plan_without_a_protocol_forecasts_or_questions_locks_and_states_each(tmp_path):
    ctx, ws = _missing_parts(tmp_path)
    with bound_workspace(ws):
        assert lock_refusal(ws) is None
    # the question of the lock shows the missing parts before the researcher answers it
    assert "H1: no protocol is written" in _lock_question(ws)
    result = world.lock(ctx, ws)
    assert result.get("ok"), result
    gaps = _gaps(ws)
    assert ("protocol_missing", "H1") in gaps
    assert {("forecast_missing", hid) for hid in ("H1", "H2", "H3")} <= gaps
    assert {("question_not_asked", key) for key in QUESTIONS} <= gaps


def test_the_students_forecast_is_locked_when_the_model_wrote_none(tmp_path):
    ctx, ws = _missing_parts(tmp_path)
    with bound_workspace(ws):
        put(ws, "student_forecasts", {"H1": 0.3})
    result = world.lock(ctx, ws)
    assert result.get("ok"), result
    # the student's number is in the lock although the model forecast no hypothesis
    assert ws.get("lock")["student_forecasts"] == {"H1": 0.3}
    assert not ws.get("lock").get("forecasts")
    gaps = _gaps(ws)
    # one gap per side: the model's for every hypothesis, the student's for those they skipped
    assert {("forecast_missing", hid) for hid in ("H1", "H2", "H3")} <= gaps
    assert {("student_forecast_missing", hid) for hid in ("H2", "H3")} <= gaps
    assert ("student_forecast_missing", "H1") not in gaps


def test_a_margin_the_researcher_wrote_as_a_record_is_the_margin_the_lock_shows(tmp_path):
    from logos_experiment_design import ledger
    from logos_experiment_design.workbench import build
    from logos_experiment_design.workspace import hypotheses_of

    ctx, ws = world.world(tmp_path)
    world.build(ctx, ws)
    with bound_workspace(ws):
        # positive control: with no statement and no record the design has no margin
        assert mapping(ws, "decision_rules")["H1"]["sesoi"] is None
        ledger.write(
            ws,
            kind="margin",
            subject="H1",
            value=1.0,
            by="researcher",
            reason="1 point on the scale",
        )
        build.rebuild(ctx, ws, next(h for h in hypotheses_of(ws) if h["id"] == "H1"))
        rule = mapping(ws, "decision_rules")["H1"]
    assert (rule["sesoi"], rule["sesoi_source_kind"]) == (1.0, "researcher")


def _lock_question(ws):
    from logos_experiment_design.tools.lock import lock_question_words

    with bound_workspace(ws):
        return lock_question_words(ws)


def test_without_a_golden_output_or_the_researchers_approval_nothing_locks(tmp_path):
    ctx, ws = _missing_parts(tmp_path)
    assert CATALOGUE[LOCK_PLAN].group is ActionGroup.pinned  # S4: the call waits for the researcher
    # an approval with no sentence of the researcher, or an answer no researcher gave, locks nothing
    assert world.lock(ctx, ws, said="")["error"] == TEACH_BACK_MISSING
    assert world.lock(ctx, ws, by="agent")["error"] == TEACH_BACK_MISSING
    assert ws.get("lock") is None
    # no golden output on the twin: the lock names what it needs
    with bound_workspace(ws):
        put(ws, "diagnosis", {})
        reason = lock_refusal(ws)
    assert reason.startswith("the lock needs an estimand of each hypothesis and a program")
    assert "golden output" in reason
    assert "error" in world.lock(ctx, ws)
    assert ws.get("lock") is None
