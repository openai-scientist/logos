"""The lock waits for three things only: an estimand of each hypothesis, a program the registry
accepts with a golden output on the twin, and the researcher's approval with a teach-back
sentence. Every other part the plan lacks is a gap it states."""

import pytest
from logos_contract.actions import CATALOGUE, ActionGroup
from logos_engine.harness import Actor, bound_workspace

from logos_experiment_design.plan import assemble
from logos_experiment_design.tools.lock import (
    LOCK_PLAN,
    TEACH_BACK_MISSING,
    _unlockable,
    lock_refusal,
)
from logos_experiment_design.workspace import mapping, put
from tests.support import world

QUESTIONS = ("prior_knowledge",)


def _missing_parts(tmp_path):
    """The confirmation round of the findings of H1 and H2: the design as code built it, with no
    protocol for H1, no forecast and no question of the researcher put."""
    ctx, ws = world.world(tmp_path, chosen=("H1", "H2"))
    world.build(ctx, ws)
    with bound_workspace(ws):
        put(ws, "protocols", {k: v for k, v in mapping(ws, "protocols").items() if k != "H1"})
    assert not mapping(ws, "forecasts")
    assert all(ws.get(key) is None for key in QUESTIONS)
    return ctx, ws


def _gaps(ws):
    with bound_workspace(ws):
        return {(g["kind"], g["field"]) for g in assemble(ws).open_gaps}


def test_the_confirmation_round_carries_every_finding_the_researcher_chose(tmp_path):
    """The lock is of every hypothesis whose finding the researcher sent back, three included."""
    ctx, ws = world.world(tmp_path, chosen=("H1", "H2", "H3"))
    world.build(ctx, ws)
    with bound_workspace(ws):
        assert {h["id"] for h in assemble(ws).hypotheses} == {"H1", "H2", "H3"}
        assert len(mapping(ws, "round")["chosen"]) == 3


def test_a_plan_without_a_protocol_forecasts_or_questions_locks_and_states_each(tmp_path):
    ctx, ws = _missing_parts(tmp_path)
    with bound_workspace(ws):
        assert lock_refusal(ws) is None
    result = world.lock(ctx, ws)
    assert result.get("ok"), result
    gaps = _gaps(ws)
    assert ("protocol_missing", "H1") in gaps
    assert {("question_not_asked", key) for key in QUESTIONS} <= gaps


@pytest.mark.parametrize(
    ("named", "state"),
    [
        # a finding about the quantity a hypothesis estimates bears on the record of the analysis
        # or of the estimand the plan holds for it, not on its adjustments
        ("estimand:H1", "open"),
        ("analysis:H1", "open"),
        # a premise nobody recorded: the finding stays open and says no record answers it
        ("covariate_role:RemoteWork->JobSat:Age", "open, no record"),
        # controls: a hypothesis the plan does not hold, and a record that is none of the plan's
        ("estimand:H9", None),
        ("fitness:table#1", None),
    ],
)
def test_a_finding_on_the_analysis_or_estimand_stays_open_in_the_lock_and_its_gaps(
    tmp_path, named, state
):
    from logos_engine import decisions

    from logos_experiment_design.ledger import STAGE
    from logos_experiment_design.workbench import risks

    attached = state is not None
    ctx, ws = _missing_parts(tmp_path)
    finding = {
        "verification": "confirmed",
        "severity": "major",
        "anchor": "plan.hypotheses[0].estimand",
        "evidence": "the coefficient of the exposure",
        "failure_scenario": "the plan reports the slope of one group as the difference of two",
        "record_id": named,
    }
    with bound_workspace(ws):
        assert not risks.open_findings(ws)  # positive control: nothing raised yet
        kept = decisions.attach_review(ws, [finding], STAGE)
        assert bool(kept) is attached
        open_ = risks.open_findings(ws)
        assert len(open_) == int(attached)
    if attached:
        assert open_[0]["anchor"] == f"{named}#1" and open_[0]["failure_scenario"].endswith(
            f"[{state}]"
        )
    assert world.lock(ctx, ws).get("ok")
    with bound_workspace(ws):
        gaps = [g for g in assemble(ws).open_gaps if g["kind"] == "review_finding_open"]
    assert [g["field"] for g in gaps] == ([f"{named}#1"] if attached else [])


@pytest.mark.parametrize("kind", ["analysis", "estimand"])
def test_a_fix_marks_the_finding_on_that_part_changed(tmp_path, kind):
    from logos_engine import decisions

    from logos_experiment_design import ledger

    ctx, ws = _missing_parts(tmp_path)
    finding = {
        "verification": "confirmed",
        "severity": "major",
        "anchor": f"plan.hypotheses[0].{kind}",
        "evidence": "the program compares the wrong groups",
        "failure_scenario": "the program tests another contrast than the one the plan states",
        "record_id": f"{kind}:H1",
    }
    with bound_workspace(ws):
        assert decisions.attach_review(ws, [finding], ledger.STAGE)

        def states() -> list[str]:
            settled = decisions.follow_changes(ledger.records(ws))
            return [c.state for r in settled if r.kind == kind for c in r.challenges]

        ledger.sync(ws, "H1")  # positive control: the program is as it was, the finding is open
        assert states() == ["open"]
        if kind == "analysis":
            programs = mapping(ws, "programs")
            assert programs["H1"]["covariates"]
            unadjusted = {**programs, "H1": {**programs["H1"], "covariates": []}}
            put(ws, "programs", unadjusted, Actor.code)
        else:
            estimands = mapping(ws, "estimands")
            stated = estimands["H1"]
            contrast = list(reversed(stated["exposure"]["contrast"]))
            updated = {**stated, "exposure": {**stated["exposure"], "contrast": contrast}}
            put(ws, "estimands", {**estimands, "H1": updated}, Actor.code)
        ledger.sync(ws, "H1")
        assert states() == ["changed"]


OWN_CODE = (
    "import statsmodels.formula.api as smf\n"
    "def analyze(df):\n"
    "    f = 'JobSat ~ C(RemoteWork) + Age'\n"
    "    fit = smf.ols(f, data=df).fit()\n"
    "    est = fit.params['RemoteWork']\n"
    "    return {'value': est, 'n': len(df)}\n"
)


def test_a_chosen_code_finding_has_its_own_record_and_can_stay_exploratory(tmp_path):
    from logos_engine import decisions

    from logos_experiment_design import ledger

    ctx, ws = _missing_parts(tmp_path)
    method = {"approach": "code", "code": OWN_CODE, "code_sha256": "a" * 64, "imports": []}
    node = {"node_id": "n04", "hypothesis_id": "H1", "line": "finding", "method": method}
    subject = "H1-n04"
    with bound_workspace(ws):
        put(ws, "round", {**mapping(ws, "round"), "chosen": [node]}, Actor.code)
        ledger.sync(ws, "H1")
        rid = f"analysis:{subject}#1"
        assert rid in {record["id"] for record in ledger.plan_records(ws)}
        for i, evidence in enumerate(("fit.params['RemoteWork']", "JobSat ~ C(RemoteWork) + Age")):
            assert decisions.attach_review(
                ws,
                [
                    {
                        "verification": "confirmed",
                        "severity": "major",
                        "anchor": "plan.hypotheses[0].chosen_analyses[0]",
                        "evidence": evidence,
                        "failure_scenario": f"wrong contrast {i}",
                        "record_id": rid,
                    }
                ],
                ledger.STAGE,
            )
        programs = mapping(ws, "programs")
        updated = {**programs, "H1": {**programs["H1"], "covariates": []}}
        put(ws, "programs", updated, Actor.code)
        ledger.sync(ws, "H1")
        open_ = decisions.open_challenges(ledger.records(ws))
        assert [record.id for record, _ in open_] == [rid, rid]
        primary = next(h for h in assemble(ws).hypotheses if h["id"] == "H1")
        assert [a["analysis_id"] for a in primary["chosen_analyses"]] == [subject]
        put(ws, "programs", programs, Actor.code)

    changed = world.lock(ctx, ws, said=f"exploration {subject}: repair the contrast")
    assert "error" in changed and ws.get("lock") is None
    assert ctx.uploads[-1][2]["decisions"][-1]["kind"] == "chosen_exploration_only"
    assert world.lock(ctx, ws).get("ok")
    with bound_workspace(ws):
        sealed = assemble(ws)
        primary = next(h for h in sealed.hypotheses if h["id"] == "H1")
        assert not primary.get("chosen_analyses")
        assert ("chosen_exploration_only", subject) in _gaps(ws)
        assert {g["field"] for g in sealed.open_gaps if g["kind"] == "review_finding_open"} == {
            rid,
            f"{rid}.{open_[1][1].id}",
        }


def test_the_researcher_keeps_a_chosen_hypothesis_exploratory_and_the_plan_labels_it_so(tmp_path):
    """A confirmation round labels the test of a chosen finding confirmatory; the researcher's
    'exploration H1: <reason>' at the lock keeps H1 in the plan with an exploratory label (S4,
    S6), and an agent's words never do."""
    ctx, ws = world.world(tmp_path, chosen=("H1", "H2", "H3"))
    world.fill(ctx, ws)

    def labels():
        with bound_workspace(ws):
            return {h["id"]: h["label"] for h in assemble(ws).hypotheses}

    before = labels()
    assert before["H1"] == "confirmatory"  # positive control: the chosen finding is confirmatory
    world.lock(ctx, ws, said="exploration H1: the test does not ask what I meant", by="agent")
    assert labels() == before
    world.lock(ctx, ws, said="exploration H1: the test does not ask what I meant")
    assert labels() == {**before, "H1": "exploratory"}
    assert world.lock(ctx, ws).get("ok")
    assert labels()["H1"] == "exploratory"


def test_the_lock_question_shows_what_the_own_code_of_a_chosen_finding_returns(tmp_path):
    from logos_experiment_design import chosen

    ctx, ws = world.world(tmp_path, chosen=("H1",))
    world.build(ctx, ws)
    with bound_workspace(ws):
        found = {**mapping(ws, "round"), "row_mode": "confirm"}
        method = {"approach": "code", "code": OWN_CODE, "code_sha256": "a" * 64, "imports": []}
        found["chosen"] = [
            {"node_id": "n-H1", "hypothesis_id": "H1", "line": "finding", "method": method}
        ]
        put(ws, "round", found, Actor.code)
        shown = " ".join(chosen.lock_lines(ws, "H1", mapping(ws, "programs")["H1"]))
        assert "fit.params['RemoteWork']" in shown and "JobSat ~ C(RemoteWork) + Age" in shown
        # control: code that returns nothing the reader can follow says so, and shows no formula
        method["code"] = "def analyze(df):\n    raise ValueError\n"
        put(ws, "round", found, Actor.code)
        bare = " ".join(chosen.lock_lines(ws, "H1", mapping(ws, "programs")["H1"]))
        assert "could not be read" in bare and "JobSat ~" not in bare


def test_the_lock_refuses_a_set_that_holds_a_column_the_researcher_said_came_after(tmp_path):
    from logos_experiment_design import ledger

    ctx, ws = _missing_parts(tmp_path)
    with bound_workspace(ws):
        held = mapping(ws, "programs")["H1"]["covariates"]
        assert held and lock_refusal(ws) is None  # positive control: nothing said yet
        ledger.write(
            ws,
            kind="column_time",
            subject=held[0],
            value="after",
            by="researcher",
            reason="said",
            answer=world.researcher_answer(ws),
        )
        assert held[0] in (lock_refusal(ws) or "")
        # their own answer, to keep adjusting for it with their reason, lets it stay
        for hid in mapping(ws, "programs"):
            reason = "it is a baseline value"
            with world.researcher_gate(ws, "mediated"):
                ledger.answer_mediated(ws, hid, held[0], ledger.KEPT_ADJUSTING, reason)
        assert lock_refusal(ws) is None


def test_an_objection_at_the_lock_stops_it_until_the_agent_closes_it_with_a_reason(tmp_path):
    from logos_engine.harness import requests
    from logos_engine.harness.actions import _answer_text

    from logos_experiment_design.tools.lock import OBJECT, lock_options, object_to_lock

    ctx, ws = _missing_parts(tmp_path)
    with bound_workspace(ws):
        assert {o.id for o in lock_options(None)} == {"approve", OBJECT}
    said = _answer_text.set("Fedu came before the tutoring")
    try:
        with bound_workspace(ws):
            object_to_lock(ctx, None, OBJECT)
    finally:
        _answer_text.reset(said)
    [held] = requests.open_of(ws)
    assert held["quote"] == "Fedu came before the tutoring"
    assert "error" in world.lock(ctx, ws) and ws.get("lock") is None
    # declining needs a reason; with it nothing is open and the same approval locks
    assert "error" in requests.answer(ws, [], held["id"], "declined", reason="short")
    assert requests.answer(ws, [], held["id"], "declined", reason="the record says so, see Fedu#2")
    assert world.lock(ctx, ws).get("ok") and ws.get("lock") is not None


@pytest.mark.parametrize(
    ("mediator", "reply", "locks"),
    [
        # the set adjusts for a column a mediator rival names: no lock until the student answers
        (True, ("researcher", "approve", ""), False),
        (True, ("researcher", "other", "recorded before, by the school"), True),
        # control: no mediator rival, nothing to ask
        (False, ("researcher", "approve", ""), True),
    ],
)
def test_a_set_with_a_mediated_column_does_not_lock_until_the_student_answers(
    tmp_path, mediator, reply, locks
):
    ctx, ws = _missing_parts(tmp_path)
    column = mapping(ws, "programs")["H1"]["covariates"][0]
    if mediator:
        rival = {"statement": f"acts through {column}", "kind": "mediator", "columns": [column]}
        found = [{**h, "inquiry": {"rivals": [rival]}} for h in ws.get("hypotheses")]
        ws.put("hypotheses", found, Actor.code)
    ctx.reply = reply
    assert ("error" not in world.lock(ctx, ws)) is locks
    assert (ws.get("lock") is not None) is locks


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
    # a gap for each hypothesis of the round the student skipped
    assert ("student_forecast_missing", "H2") in gaps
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
        states = [mapping(ws, "decision_rules")["H1"]["sesoi_state"]]
        assert assemble(ws).hypotheses[0]["decision_rule"]["sesoi_source"] is None
        for value, reason in ((None, "not known"), (1.0, "1 point on the scale")):
            ledger.write(
                ws,
                kind="margin",
                subject="H1",
                value=value,
                by="researcher",
                reason=reason,
                answer=world.researcher_answer(ws),
            )
            build.rebuild(ctx, ws, next(h for h in hypotheses_of(ws) if h["id"] == "H1"))
            rule = mapping(ws, "decision_rules")["H1"]
            states.append(rule["sesoi_state"])
            shown = assemble(ws).hypotheses[0]["decision_rule"]
            assert shown["sesoi_source"]
            # whether or not they gave a margin, the plan keeps every size and the power at each
            assert shown["sesoi_range"]
            ids = [p["id"] for p in shown["power_curve"]["points"]]
            assert ids[: len(shown["sesoi_range"])] == [p["id"] for p in shown["sesoi_range"]]
            if value is not None:
                # the stated margin is a point of its own, with its power or the reason it has none
                stated = [p for p in shown["power_curve"]["points"] if p["value"] == value]
                assert len(stated) == 1 and ("power" in stated[0] or stated[0]["not_computed"])
    assert (rule["sesoi"], rule["sesoi_source_kind"]) == (1.0, "researcher")
    assert states == ["not_asked", "asked_none", "stated"]


REDO = "run-redo-0001"


def _redo_views(ctx):
    """What the Platform sends the redo of a run whose stage run stopped before it ended: the
    records the stage run published as the researcher answered (the newest decisions object),
    each as a premise that names the run and the record it came from, an order once for each
    exposure it was read against."""
    from logos_contract import EXPERIMENT_DESIGN_DECISIONS
    from logos_contract.artifacts import PROJECT_VIEWS, carried_ref
    from logos_contract.handoff_decisions import Decision

    *_, (_, _, body) = [u for u in ctx.uploads if u[1] == EXPERIMENT_DESIGN_DECISIONS]
    premises = []
    for item in body["decisions"]:
        r = Decision.model_validate(item)
        for exposure in body["orders"].get(r.subject, []) if r.kind == "column_time" else [[]]:
            rid = f"rec-{len(premises)}"
            refs = [carried_ref(REDO, rid), *r.evidence_refs]
            carried = r.model_copy(update={"id": f"{r.id}@{rid}", "evidence_refs": refs})
            premises.append(
                {
                    "record": carried.model_dump(mode="json"),
                    "run_id": REDO,
                    "record_id": rid,
                    "settled_at": "2026-11-23T10:00:00",
                    "exposure": exposure,
                }
            )
    return {"schema": PROJECT_VIEWS, "run_id": REDO, "premises": premises}


def test_the_researchers_margin_is_read_before_it_is_asked_and_survives_a_redo(tmp_path):
    from logos_contract.artifacts import carried_from
    from logos_contract.handoff_decisions import EXPOSURE_FORM, MARGIN
    from logos_engine.decisions import researcher_answer

    from logos_experiment_design import ledger

    (tmp_path / "first").mkdir()
    (tmp_path / "redo").mkdir()
    ctx, ws = world.world(tmp_path / "first")
    world.build(ctx, ws)
    # positive control: with no record of the researcher the question is asked
    world.margin(ctx, ws, "H1", "1")
    assert len(ctx.asked) == 1
    with bound_workspace(ws):
        assert mapping(ws, "decision_rules")["H1"]["sesoi"] == 1.0
        said = researcher_answer(ledger.records(ws), MARGIN, "H1")
    assert said is not None and said.value == 1.0 and said.evidence_refs[0] == "said:margin:H1"
    # the same run asks it no more, and the answer says where it was given
    again = world.call(ctx, ws, "ask_margin", hypothesis_id="H1")
    assert len(ctx.asked) == 1 and again["from"][0] == "said:margin:H1"
    # whom to compare with whom is one record of the researcher for each hypothesis it asks
    world.call(ctx, ws, "show_levels", **world.LEVELS)
    ctx.reply = ("researcher", "pair_0", "")
    world.call(ctx, ws, "ask_comparison")
    compared = len(ctx.asked) - 1
    assert compared >= 1
    world.call(ctx, ws, "ask_comparison")
    assert len(ctx.asked) == 1 + compared
    with bound_workspace(ws):
        reference = mapping(ws, "programs")["H1"]["reference_level"]
        form = researcher_answer(ledger.records(ws), EXPOSURE_FORM, "H1")
    assert form is not None and form.value["contrast"][0] == reference
    # the order of the columns is asked once, and the stage run stops before it ends
    unplaced = ("Country", "WorkExp", "Age", "EdLevel", "OrgSize")
    world.open_timeline(ws, *unplaced)
    world.judge_unplaced(ws, *unplaced)
    ctx.reply = world.timing_reply(ws)
    before = len(ctx.asked)
    world.call(ctx, ws, "confirm_timing")
    assert len(ctx.asked) > before
    # a redo takes the records the Platform keeps: no question again, the same value in the rule
    ctx2, ws2 = world.world(tmp_path / "redo", views=_redo_views(ctx))
    world.build(ctx2, ws2)
    again = world.call(ctx2, ws2, "ask_margin", hypothesis_id="H1")
    assert ctx2.asked == [] and again["stated"] is True
    world.call(ctx2, ws2, "show_levels", **world.LEVELS)
    redo = world.call(ctx2, ws2, "ask_comparison")
    assert ctx2.asked == [] and len(redo["from"]) == compared
    world.open_timeline(ws2, *unplaced)
    world.judge_unplaced(ws2, *unplaced)
    timed = world.call(ctx2, ws2, "confirm_timing")
    assert ctx2.asked == [] and sorted(timed["carried"]) == sorted(unplaced)
    with bound_workspace(ws2):
        assert mapping(ws2, "decision_rules")["H1"]["sesoi"] == 1.0
        assert mapping(ws2, "programs")["H1"]["reference_level"] == reference
        redone = researcher_answer(ledger.records(ws2), MARGIN, "H1")
    assert redone is not None and "said:margin:H1" in redone.evidence_refs
    assert carried_from(redone) == REDO
    # the other hypotheses had no answer: their question is asked
    world.margin(ctx2, ws2, "H2", "10")
    assert len(ctx2.asked) == 1


def test_the_first_round_locks_on_an_approval_with_no_sentence_and_the_second_does_not(tmp_path):
    """Control of the refusals above: they are the confirmation round's. The first round, which
    reads exploration rows only, locks a direction on the researcher's approval alone."""
    ctx, ws = world.world(tmp_path)
    world.build(ctx, ws)
    from logos_experiment_design.tools.lock import record_objection

    said = "exposure_form:H1#1: I meant more maintenance_hours, not two levels."
    with bound_workspace(ws):
        reply = record_objection(ctx, None, said)
    context = reply["clarification"]
    assert context["researcher_words"] == said
    assert context["hypotheses"][0]["id"] == "H1"
    assert context["hypotheses"][0]["exposure"] == ["RemoteWork"]
    assert any(r["id"] == "exposure_form:H1#1" for r in context["records"])
    assert ws.get("lock") is None and ws.get("teach_back_check") is None
    assert world.lock(ctx, ws, said="").get("ok") and ws.get("lock") is not None
    (tmp_path / "second").mkdir()
    ctx2, ws2 = _missing_parts(tmp_path / "second")
    assert world.lock(ctx2, ws2, said="")["error"] == TEACH_BACK_MISSING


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


def test_a_difference_the_researcher_asked_to_follow_is_asked_once_and_then_stated(
    tmp_path, monkeypatch
):
    """The review reads a column as one the design does not adjust for and the agent keeps it on
    its own reason: the researcher is asked once, and the set the agent then chose decides."""
    from logos_experiment_design import premises
    from logos_experiment_design.tools import described

    ctx, ws = _missing_parts(tmp_path)
    with bound_workspace(ws):
        held = mapping(ws, "programs")["H1"]["covariates"]
    column = held[0]
    monkeypatch.setattr(
        premises, "grounds", lambda w, hid: {column: {"enters": False}} if hid == "H1" else {}
    )
    ctx.reply = ("researcher", "follow", "")
    asks = lambda: ctx.headers.count("Adjustment")  # noqa: E731
    first = world.lock(ctx, ws)
    assert "the described set: call set_adjustment" in first["error"] and asks() == 1
    # before the agent acts again the researcher is not asked again, and the lock stays refused
    assert "call set_adjustment" in world.lock(ctx, ws)["error"] and asks() == 1
    # the lock question is not put at all while code knows it will refuse
    with bound_workspace(ws):
        assert "call set_adjustment" in _unlockable(ws)
    kept = "the baseline value is kept as a cause of both ends"
    assert world.call(ctx, ws, "set_adjustment", hypothesis_id="H1", covariates=held, reason=kept)
    with bound_workspace(ws):
        assert _unlockable(ws) is None
    assert world.lock(ctx, ws).get("ok") and asks() == 1
    # the lock records the set as the researcher's, so the review's read no longer differs from it
    with bound_workspace(ws):
        assert described.differences(ws, "H1") == ([], [])


def test_a_column_in_the_set_the_researcher_approved_is_not_a_difference_to_arbitrate(
    tmp_path, monkeypatch
):
    """The review reads the rows as not needing a column the researcher approved in the set: the
    approved set stands and they are not asked to choose between it and the review."""
    from logos_experiment_design import ledger, premises
    from logos_experiment_design.tools import described

    ctx, ws = _missing_parts(tmp_path)
    with bound_workspace(ws):
        held = mapping(ws, "programs")["H1"]["covariates"]
        column = held[0]
        monkeypatch.setattr(
            premises, "grounds", lambda w, hid: {column: {"enters": False}} if hid == "H1" else {}
        )
        assert described.differences(ws, "H1") == ([], [column])  # positive control
        ledger.write(
            ws,
            kind=ledger.ADJUSTMENT_SET,
            subject="H1",
            value=sorted(held),
            by="researcher",
            reason="the main set approved with the plan",
            answer=world.researcher_answer(ws),
        )
        assert described.differences(ws, "H1") == ([], [])


def _partition_views(sha, state):
    from logos_contract.artifacts import PROJECT_VIEWS

    part = {
        "snapshot_sha256": sha,
        "rows": "e" * 64,
        "part": "confirmation",
        "state": state,
        "run_ids": ["run-earlier-0001"],
        "count": 1,
    }
    return {
        "schema": PROJECT_VIEWS,
        "run_id": "run-now",
        "snapshot_sha256": sha,
        "partitions": [part],
    }


@pytest.mark.parametrize(
    ("state", "confirmatory_offered"),
    [
        # the rows an earlier run opened cannot carry a confirmatory lock: the Platform refuses it
        ("unsealed", False),
        # control: rows only fixed by a lock, nothing opened, are still offered
        ("sealed", True),
    ],
)
def test_a_confirmatory_lock_is_not_offered_on_confirmation_rows_an_earlier_run_opened(
    tmp_path, state, confirmatory_offered
):
    from logos_experiment_design.tools.lock import EXPLORE_ALL, OBJECT, lock_options

    views = _partition_views(world.FILE_SHA, state)
    _ctx, ws = world.world(tmp_path, chosen=("H1", "H2"), views=views)
    with bound_workspace(ws):
        ids = {o.id for o in lock_options(None)}
    assert ("approve" in ids) is confirmatory_offered
    assert (EXPLORE_ALL in ids) is (not confirmatory_offered)
    assert OBJECT in ids


def test_the_lock_question_counts_the_rows_the_split_drew_not_the_planned_share(tmp_path):
    from logos_experiment_design.tools.lock import _split_words
    from logos_experiment_design.workspace import part_rows

    _ctx, ws = world.world(tmp_path, chosen=("H1", "H2"))
    with bound_workspace(ws):
        put(
            ws,
            "split",
            {
                **mapping(ws, "split"),
                "parts": {"confirmation": 2410, "reserve": 590},
                "n_rows": world.N_ROWS,
            },
        )
        assert part_rows(ws, "confirmation") == 2410  # drawn, not the planned 2400
        assert part_rows(ws, "reserve") == 590
        said = _split_words(ws)
        assert "2410" in said and "2400" not in said
