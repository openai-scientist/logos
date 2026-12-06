"""change_family, the guard of a workbench run and the teach-back the lock needs."""

from __future__ import annotations

import pytest
from logos_contract.actions import ActionGroup, ActionType
from logos_engine.harness import bound_workspace

from logos_experiment_design.tools.lock import LOCK_PLAN, TEACH_BACK_MISSING
from logos_experiment_design.workbench import state
from tests.support import world
from tests.workbench.test_design import _built

LOCK_PLAN_ACTION = ActionType(name=LOCK_PLAN, group=ActionGroup.pinned)


REASON = "Country is fixed at birth, so it was recorded before the exposure."
#: Country as a common cause fixed before the exposure, in the parts the agent states.
PARTS = {
    key: {"answer": answer, "sentence": REASON}
    for key, answer in (
        ("exposure_changes_it", "no"),
        ("outcome_changes_it", "no"),
        ("it_changes_exposure", "yes"),
        ("it_changes_outcome", "yes"),
        ("fixed", "before"),
    )
}


def _open_country(tmp_path, word):
    """A workbench run in which the timeline no longer places Country and the researcher answered
    ``word`` for it ("" is unknown)."""
    from logos_experiment_design.tools.timing import ANSWER
    from tests.unit.test_confirm_timing import script

    ctx, ws, _ = _built(tmp_path)
    world.open_timeline(ws, "Country")
    world.judge_unplaced(ws, "Country")
    words = {"Country": word} if word else {}
    script(ctx, ("researcher", ANSWER, "", words))
    world.call(ctx, ws, "confirm_timing")
    return ctx, ws, ["Country"]


def test_a_column_the_researcher_said_the_exposure_changed_is_refused_whatever_the_reason(tmp_path):
    ctx, ws, columns = _open_country(tmp_path, "changed")
    send = {"hypothesis_id": "H1", "covariates": columns, "reason": "Country is a common cause."}
    result = world.call(ctx, ws, "set_adjustment", **send, order_parts={"Country": PARTS})
    assert "error" in result
    assert ws.get(state.ADJUSTMENT) is None


def test_a_fork_with_a_later_column_does_not_condition_the_main_cohort(tmp_path):
    from logos_experiment_design.plan import current_diagnosis, main_program, robustness_forks

    ctx, ws, columns = _open_country(tmp_path, "changed")
    main = main_program(ws, "H1")
    diagnosis = current_diagnosis(ws, "H1")
    result = world.call(
        ctx,
        ws,
        "set_fork",
        hypothesis_id="H1",
        name="later_adjustment",
        covariates=[*main.covariates, *columns],
        change="Adds the later column to the model.",
        reason="Checks the result of deliberately conditioning on a later measurement.",
    )

    assert "error" not in result
    fork = next(f for f in robustness_forks(ws, "H1") if f["name"] == "later_adjustment")
    assert set(columns) <= set(fork["program"].covariates)
    assert result["main_complete_on"] == main.complete_on
    assert main_program(ws, "H1") == main
    assert current_diagnosis(ws, "H1") == diagnosis


def test_a_fork_with_a_column_not_settled_before_the_exposure_reads_its_own_rows(tmp_path):
    """AISelect is an exposure (recorded alongside it): the main program's rows are not selected
    on it, and the fork says it reads its own."""
    from logos_experiment_design.plan import current_diagnosis, main_program, robustness_forks

    ctx, ws, _ = _open_country(tmp_path, "changed")
    main = main_program(ws, "H1")
    before = current_diagnosis(ws, "H1")
    assert before is not None and before["light"]
    result = world.call(
        ctx,
        ws,
        "set_fork",
        hypothesis_id="H1",
        name="different_adjustment",
        covariates=[*main.covariates[:-1], "AISelect"],
        change="Trades an adjustment column for AI selection.",
        reason="Compares the two adjustment sets.",
    )

    assert "error" not in result
    assert "AISelect" not in result["main_complete_on"]
    assert "AISelect" not in main_program(ws, "H1").complete_on
    fork = next(f for f in robustness_forks(ws, "H1") if f["name"] == "different_adjustment")
    assert "AISelect" in fork["own_rows"]
    # the main program is the same, so the lock evidence is too
    assert current_diagnosis(ws, "H1")["program_sha256"] == before["program_sha256"]
    assert world.lock(ctx, ws)["ok"]


@pytest.mark.parametrize("agent_set", [True, False])
def test_the_agents_set_is_the_main_set_and_only_what_it_chose_becomes_the_researchers(
    tmp_path, agent_set
):
    """S4: a column nobody ordered enters on the agent's reason and its order stays the agent's,
    stated in the plan as unconfirmed; approving the plan makes the agent's set the researcher's
    decision, and never turns code's default into one (positive control: the agent's set does)."""
    from logos_contract.handoff_decisions import ADJUSTMENT_SET, COLUMN_TIME, in_force

    from logos_experiment_design import ledger
    from logos_experiment_design.plan import assemble
    from logos_experiment_design.workspace import mapping

    ctx, ws, columns = _open_country(tmp_path, "")
    if agent_set:
        send = {
            "hypothesis_id": "H1",
            "covariates": columns,
            "reason": "Country is a common cause.",
        }
        assert "error" not in world.call(ctx, ws, "set_adjustment", **send)
        assert mapping(ws, "programs")["H1"]["covariates"] == columns
        order = in_force(ledger.records(ws), COLUMN_TIME, "Country")
        assert (order.by, order.status) == ("agent", "proposed")
        entry = assemble(ws).robustness["H1"]
        assert "Country" in entry["timing_agent_order"]
        assert entry["timing_agent_order"]["Country"]
    with world.researcher_gate(ws, "lock"):  # the lock is the researcher's approval
        ledger.approve_adjustments(ws)
    held = in_force(ledger.records(ws), ADJUSTMENT_SET, "H1")
    assert (held.by, held.status) == (
        ("researcher", "confirmed") if agent_set else ("code", "proposed")
    )


def test_a_stored_timing_line_stops_naming_a_column_the_researcher_placed_since(tmp_path):
    """One owner for the timing: the researcher's records. A line stored when the question was asked
    is read through them, so the plan never says a placed column is unconfirmed (positive control:
    the line stands until they place it)."""
    from logos_experiment_design import ledger, timing

    ctx, ws, _ = _built(tmp_path)
    line = {
        "kind": "unknown",
        "column": "Age",
        "hypotheses": ["H1"],
        "decision": "",
        "reason": "stored at the question",
        "reopen": timing.REOPEN,
    }
    ws.put(timing.KEY, {**(ws.get(timing.KEY) or {}), "decided_by_code": [line]}, state.Actor.code)

    def named():
        with bound_workspace(ws):
            return [x["column"] for x in timing.timing_entry(ws, "H1").get("code_decided", [])]

    assert "Age" in named()
    with world.researcher_gate(ws, "timing"):
        ledger.researcher_order(ws, "Age", "before")
    assert "Age" not in named()
    with bound_workspace(ws):
        assert timing.timing_entry(ws, "H1")["timing_answers"]["Age"] == "before"


def test_the_lock_tool_needs_the_researchers_sentence(tmp_path):
    ctx, ws, _ = _built(tmp_path, chosen=("H1", "H2"))
    result = world.call(ctx, ws, "lock_plan")
    assert result["error"] == TEACH_BACK_MISSING
    assert ws.get("lock") is None


@pytest.mark.parametrize(
    ("found", "locks_first", "stored"),
    [
        # S4: a sentence that states something other than the plan is shown, never locked unseen;
        # approving with the same sentence again keeps it as theirs
        (["exposure"], False, {"kept_by_researcher": True}),
        # control: a sentence that matches the plan locks at once
        ([], True, {"compared": True, "differs": []}),
        # a comparison that could not run holds nobody back, and the record says it did not run
        (None, True, {"compared": False}),
    ],
)
def test_a_teach_back_that_differs_from_the_plan_is_shown_before_the_lock(
    tmp_path, monkeypatch, found, locks_first, stored
):
    from types import SimpleNamespace

    from logos_experiment_design.tools import teach_back

    sentence = world.TEACH_BACK

    def compare(ctx, name, **kwargs):
        if found is None:
            raise RuntimeError("no model")
        said = [
            teach_back._Difference(part=p, quote=sentence, plan="glucose to diabetes")
            for p in found
        ]
        return SimpleNamespace(output=teach_back._Compared(differences=said))

    monkeypatch.setattr(teach_back, "run_call_blocking", compare)
    ctx, ws, _ = _built(tmp_path, chosen=("H1", "H2"))
    first = world.lock(ctx, ws)
    assert ("error" not in first) is locks_first and (ws.get("lock") is not None) is locks_first
    if not locks_first:
        assert ws.get("teach_back") is None  # nothing is stored as locked
        assert world.lock(ctx, ws)["ok"]
    kept = ws.get("teach_back")
    assert kept["text"] == sentence
    assert {k: kept.get(k) for k in stored} == stored
    assert len(kept.get("differs") or []) == len(found or [])
    # the plan states a sentence nobody set against it; one that was compared leaves no such gap
    unread = [g for g in state.gaps_of(ws) if g["kind"] == "teach_back_not_compared"]
    assert bool(unread) is (found is None)


def test_a_lock_that_no_longer_matches_the_plan_can_be_asked_again(tmp_path):
    from logos_experiment_design import items
    from logos_experiment_design.guards import LOCKED, locked_guard
    from logos_experiment_design.plan import assemble, lock_for
    from logos_experiment_design.tools.family import CHANGE_FAMILY
    from logos_experiment_design.tools.lock import lock_refusal

    ctx, ws, _ = _built(tmp_path)
    with bound_workspace(ws):
        lock = lock_for(ws, assemble(ws), "researcher", "2026-01-01T00:00:00Z")
        ws.put("lock_renders", items.render_hashes(ws), state.Actor.code)
        ws.put("lock", lock.model_dump(mode="json"), state.Actor.agent)
        # positive control: a lock that matches its plan stays closed to every change
        assert items.check_lock(ws).ok
        assert locked_guard(LOCK_PLAN_ACTION, {}) == LOCKED
        assert lock_refusal(ws) == "the plan is locked already"
        # the plan moves under the lock: nothing is handed on, so the researcher is asked again
        state.add_gap(ws, "diagnosis_not_done", "design_diagnosis", "diagnosis: another text")
        assert not items.check_lock(ws).ok
        assert locked_guard(LOCK_PLAN_ACTION, {}) is None
        assert lock_refusal(ws) != "the plan is locked already"
        # and no other tool may change the plan meanwhile
        assert locked_guard(CHANGE_FAMILY, {}) == LOCKED


def _said(tmp_path, role, placed):
    """A workbench run in which the researcher said, in the hypothesis stage, the ``role`` of
    Country for the pair of H1, and placed it before the exposure in the stage ``placed``, in the
    shapes stored in run2a."""
    from logos_contract.handoff_decisions import COLUMN_TIME, COVARIATE_ROLE, Decision, role_subject
    from logos_engine.decisions import OBJECT

    from logos_experiment_design.workspace import hypothesis_of

    ctx, ws, _ = _built(tmp_path)
    world.open_timeline(ws, "Country")
    world.judge_unplaced(ws, "Country")
    h1 = hypothesis_of(ws, "H1")
    pair = role_subject(h1["exposure"][0], h1["outcome"][0], "Country")
    said = {"by": "researcher", "evidence_refs": ["said:said:8806eccac99c"], "status": "confirmed"}
    said["answer_ref"] = "quote:said:8806eccac99c"
    said |= {"stage": "hypothesis", "at": "2026-11-22", "reason": "các cột này có trước"}
    held = []
    if role:
        rid = f"covariate_role:{pair}#9"
        held.append(Decision(id=rid, kind=COVARIATE_ROLE, subject=pair, value=role, **said))
    if placed:
        oid, said["stage"] = "column_time:Country#9", placed
        held.append(Decision(id=oid, kind=COLUMN_TIME, subject="Country", value="before", **said))
    records = [*(ws.get(OBJECT) or []), *(d.model_dump(mode="json") for d in held)]
    ws.put(OBJECT, records, state.Actor.code)
    return ctx, ws


WHY = "the student says Country is fixed by the sampling frame"


@pytest.mark.parametrize(
    ("role", "placed", "reply", "refused", "left"),
    [
        # run2a: a common cause the researcher placed before the exposure, left out of the set,
        # and nobody answered the question: the set is refused
        ("common_cause", "hypothesis", ("agent", "adjust", ""), True, None),
        # leaving it out with no reason is no decision of theirs: picked alone, or other with
        # nothing typed
        ("common_cause", "hypothesis", ("researcher", "leave_out", ""), True, None),
        ("common_cause", "hypothesis", ("researcher", "other", "  "), True, None),
        # the researcher leaves it out with the reason they typed under other: the set stands,
        # the lock shows the reason
        ("common_cause", "hypothesis", ("researcher", "other", WHY), False, WHY),
        # the researcher keeps it: the set holds it
        ("common_cause", "hypothesis", ("researcher", "adjust", ""), False, None),
        # controls: no role of theirs, or no order of theirs, owes nothing
        (None, "hypothesis", ("agent", "adjust", ""), False, ""),
        ("common_cause", None, ("agent", "adjust", ""), False, None),
        # run2a's Fedu: placed before at this stage's timing question, no role of theirs, left out
        # of the set: ruled at the lock, never open
        (None, "experiment_design", ("agent", "adjust", ""), False, ""),
    ],
)
def test_a_common_cause_the_researcher_placed_before_leaves_the_set_only_by_their_reason(
    tmp_path, role, placed, reply, refused, left
):
    from logos_experiment_design.tools.lock import left_out, open_columns
    from logos_experiment_design.workspace import mapping

    ctx, ws = _said(tmp_path, role, placed)
    ctx.reply = reply
    before = len(ctx.questions)
    others = [c for c in mapping(ws, "programs")["H1"]["covariates"] if c != "Country"]
    send = {"hypothesis_id": "H1", "covariates": others, "reason": "The set the agent argues for."}

    result = world.call(ctx, ws, "set_adjustment", **send)

    assert ("error" in result) is refused
    assert (len(ctx.questions) > before) is (role is not None and placed is not None)
    with bound_workspace(ws):
        assert left_out(ws, "H1").get("Country") == left
        # an order of theirs is ruled at the lock, never open
        assert ("Country" in open_columns(ws, "H1")) is (placed is None)


@pytest.mark.parametrize(
    ("role", "mediator", "reply", "refused", "value", "kept"),
    [
        # the agent's mediator rival names Country, which the set adjusts for: the student decides;
        # keeping it takes their reason, which is recorded as theirs
        ("common_cause", True, ("researcher", "other", WHY), False, "kept_adjusting", True),
        ("common_cause", True, ("researcher", "remove", ""), False, "left_out", False),
        # a keep with no reason, or an answer nobody gave, is no decision: nothing is recorded
        ("common_cause", True, ("researcher", "keep", ""), True, None, True),
        ("common_cause", True, ("agent", "keep", ""), True, None, True),
        # control: no mediator rival, no question
        ("common_cause", False, ("researcher", "other", WHY), False, None, True),
        # a role the student confirmed (a collider) bars the column the same way, with no rival:
        # only their own answer keeps it in the set
        ("collider", False, ("agent", "keep", ""), True, None, True),
        ("collider", False, ("researcher", "other", WHY), False, "kept_adjusting", True),
        ("collider", False, ("researcher", "remove", ""), False, "left_out", False),
    ],
)
def test_a_set_that_adjusts_for_a_column_a_mediator_rival_names_asks_the_student_once(
    tmp_path, role, mediator, reply, refused, value, kept
):
    from logos_contract.handoff_decisions import ADJUSTMENT_SET, in_force

    from logos_experiment_design import ledger
    from logos_experiment_design.workspace import mapping

    ctx, ws = _said(tmp_path, role, "hypothesis")
    asks = mediator or role != "common_cause"
    if mediator:
        rival = {
            "statement": "paid acts through Country",
            "kind": "mediator",
            "columns": ["Country"],
        }
        found = [dict(h) for h in ws.get("hypotheses")]
        for h in found:
            h["inquiry"] = {**(h.get("inquiry") or {}), "rivals": [rival]}
        ws.put("hypotheses", found, state.Actor.code)
    ctx.reply = reply
    asked = len(ctx.questions)
    covs = [*mapping(ws, "programs")["H1"]["covariates"], "Country"]
    send = {
        "hypothesis_id": "H1",
        "covariates": list(dict.fromkeys(covs)),
        "reason": "The set the agent argues for.",
    }
    result = world.call(ctx, ws, "set_adjustment", **send)
    assert ("error" in result) is refused
    assert (len(ctx.questions) > asked) is asks
    held = in_force(ledger.records(ws), ADJUSTMENT_SET, "H1:Country")
    assert (held.value if held is not None and held.by == "researcher" else None) == value
    if asks and not refused:
        assert held.reason  # the student's reason, or the choice they made
        assert ("Country" in mapping(ws, "programs")["H1"]["covariates"]) is kept
        # asked once: the same set again puts no question
        asked = len(ctx.questions)
        world.call(ctx, ws, "set_adjustment", **send)
        assert len(ctx.questions) == asked


def test_a_researchers_leaving_out_is_a_record_of_its_own_and_the_set_stays_the_agents(tmp_path):
    from logos_contract.handoff_decisions import ADJUSTMENT_SET, in_force

    from logos_experiment_design import ledger
    from logos_experiment_design.tools.lock import left_out
    from logos_experiment_design.workspace import mapping

    ctx, ws = _said(tmp_path, "common_cause", "hypothesis")
    ctx.reply = ("researcher", "other", WHY)
    others = [c for c in mapping(ws, "programs")["H1"]["covariates"] if c != "Country"]
    send = {"hypothesis_id": "H1", "reason": "The set the agent argues for."}
    assert "error" not in world.call(ctx, ws, "set_adjustment", covariates=others, **send)

    held = ledger.records(ws)
    drop = in_force(held, ADJUSTMENT_SET, "H1:Country")
    assert (drop.by, drop.status, drop.value, drop.reason) == (
        "researcher",
        "confirmed",
        "left_out",
        WHY,
    )
    assert in_force(held, ADJUSTMENT_SET, "H1").by == "agent"
    # the agent revises its set afterwards: its record, no question, the drop still holds
    asked = len(ctx.questions)
    assert "error" not in world.call(ctx, ws, "set_adjustment", covariates=others[1:], **send)
    revised = in_force(ledger.records(ws), ADJUSTMENT_SET, "H1")
    assert (revised.by, revised.value) == ("agent", sorted(others[1:]))
    assert len(ctx.questions) == asked
    with bound_workspace(ws):
        assert left_out(ws, "H1")["Country"] == WHY


@pytest.mark.parametrize(("unit", "repair"), [("repair-lock-1", "lock"), (None, None)])
def test_a_set_a_repair_pass_chose_is_shown_as_the_repairs(tmp_path, unit, repair):
    from logos_engine.harness.contract import current_unit

    from logos_experiment_design.workbench.choices import repaired_by

    ctx, ws = _said(tmp_path, "common_cause", "hypothesis")
    send = {"hypothesis_id": "H1", "covariates": ["Country"], "reason": "The set the repair chose."}
    token = current_unit.set(unit)
    try:
        assert "error" not in world.call(ctx, ws, "set_adjustment", **send)
    finally:
        current_unit.reset(token)
    assert repaired_by(ws, "H1") == repair


def test_the_set_a_researcher_approved_at_an_earlier_lock_is_the_main_set_of_a_rerun(tmp_path):
    """The same recorded decision gives the same ``program.covariates``: the Platform's views carry
    the set the researcher approved, this run takes it for the hypothesis with the same pair, and
    the design is built on it with no call of the agent."""
    from logos_contract.artifacts import PROJECT_VIEWS
    from logos_contract.handoff_decisions import ADJUSTMENT_SET
    from logos_engine.harness import Actor

    from logos_experiment_design import ledger
    from logos_experiment_design.workspace import hypotheses_of, hypothesis_of, mapping

    ctx, ws, _ = _built(tmp_path)
    default = list(mapping(ws, "programs")["H1"]["covariates"])
    approved = default[1:]
    record = {
        "id": "adjustment_set:H9#sel@run-earlier-0001",
        "kind": ADJUSTMENT_SET,
        "subject": "H9",
        "value": approved,
        "by": "researcher",
        "status": "confirmed",
        "stage": "experiment_design",
        "at": "2026-11-18T10:00:00",
        "answer_ref": "gate:run-earlier-0001:adjustment",
        "evidence_refs": [
            "carried:run-earlier-0001:rec-adj",
            *ledger.pair_ref(hypothesis_of(ws, "H1")),
        ],
    }
    views = {
        "schema": PROJECT_VIEWS,
        "run_id": ctx.run_id,
        "premises": [
            {
                "record": record,
                "run_id": "run-earlier-0001",
                "record_id": "rec-adj",
                "question": "",
                "settled_at": "2026-11-18T10:00:00",
                "exposure": [],
            }
        ],
    }
    ctx.inputs = [*ctx.inputs, world.input_file(tmp_path, PROJECT_VIEWS, "views.json", views)]
    with bound_workspace(ws):
        taken = ledger.earlier_answers(ctx, hypotheses_of(ws))
        assert [(r.subject, r.value) for r in taken] == [("H1", approved)]
        # the id names this run's hypothesis, as the subject does
        assert [r.id for r in taken] == ["adjustment_set:H1#sel@run-earlier-0001"]
        held = [*ws.get(ledger.OBJECT), *(r.model_dump(mode="json") for r in taken)]
        ws.put(ledger.OBJECT, held, Actor.code)
        from logos_experiment_design.workbench import build

        build.rebuild(ctx, ws, hypothesis_of(ws, "H1"))
    assert mapping(ws, "programs")["H1"]["covariates"] == approved
    assert ws.get(state.ADJUSTMENT) is None
    # the agent's own call of another set does not replace it: main stays, a fork holds the set
    send = {"hypothesis_id": "H1", "reason": "The set the agent argues for in this run."}
    assert "error" not in world.call(ctx, ws, "set_adjustment", covariates=default, **send)
    assert mapping(ws, "programs")["H1"]["covariates"] == approved
    assert ws.get(state.ADJUSTMENT) is None
    forks = {f["name"]: f for f in mapping(ws, "robustness")["H1"]["forks"]}
    assert forks["agent_adjustment"]["program"]["covariates"] == default


def test_a_common_cause_an_agent_recorded_and_the_set_leaves_out_is_a_decision_and_a_limit(
    tmp_path,
):
    """S6: a recorded common cause the set leaves out holds a decision with its reason and reaches
    the plan as an open limit; code never adds the column (positive control: the set that holds
    it states no such limit)."""
    from logos_contract.handoff_decisions import (
        ADJUSTMENT_SET,
        COVARIATE_ROLE,
        Decision,
        in_force,
        role_subject,
    )
    from logos_engine.decisions import OBJECT

    from logos_experiment_design import ledger
    from logos_experiment_design.plan import assemble
    from logos_experiment_design.workspace import hypothesis_of, mapping

    ctx, ws = _said(tmp_path, None, "hypothesis")
    h1 = hypothesis_of(ws, "H1")
    subject = role_subject(h1["exposure"][0], h1["outcome"][0], "Country")
    role = Decision(
        id=f"covariate_role:{subject}#1",
        kind=COVARIATE_ROLE,
        subject=subject,
        value="common_cause",
        by="agent",
        status="standing",
        stage="experiment_design",
        at="2026-11-22",
        reason="Country is fixed before the exposure",
    )
    ws.put(OBJECT, [*(ws.get(OBJECT) or []), role.model_dump(mode="json")], state.Actor.code)
    held = mapping(ws, "programs")["H1"]["covariates"]
    others = [c for c in held if c != "Country"]
    send = {"hypothesis_id": "H1", "reason": "The set the agent argues for, without Country."}

    def limits():
        return [g["field"] for g in assemble(ws).open_gaps if g["kind"] == "common_cause_left_out"]

    result = world.call(ctx, ws, "set_adjustment", covariates=others, **send)

    assert "error" not in result and "Country" in result["common_cause_left_out"]
    assert "Country" not in mapping(ws, "programs")["H1"]["covariates"]
    decision = in_force(ledger.records(ws), ADJUSTMENT_SET, "H1:Country")
    assert (decision.by, decision.value) == ("agent", "left_out") and decision.reason
    assert limits() == ["H1.Country"]
    assert "error" not in world.call(ctx, ws, "set_adjustment", covariates=held, **send)
    assert limits() == []


def test_a_rival_has_a_locked_design_with_its_predictions_or_the_agents_reason_or_no_test(tmp_path):
    """The wire shape of what the plan holds for each rival (the execution stage reads it): the
    design the agent made is a program the lock pins, sealed as a rival test beside what each
    explanation predicts; a reason that the table cannot tell the rival is carried as the agent's;
    a rival with neither carries no test (positive control for the absence)."""
    from logos_experiment_design.plan import assemble, plan_program_hashes
    from logos_experiment_design.tools import design_tools
    from logos_experiment_design.workspace import mapping

    ctx, ws, _ = _built(tmp_path)

    def fork(send):
        held = next(t for t in design_tools() if t.tool.name == "set_fork")
        with bound_workspace(ws):
            return held.tool.run(ctx, held.tool.args(**send))

    rivals = [
        {
            "statement": "paid acts through Country",
            "kind": "mediator",
            "columns": ["Country"],
            "distinguishable": True,
        },
        {"statement": "one site filled the table", "kind": "selection", "columns": []},
        {"statement": "a third cause not in the table", "kind": "confounder", "columns": []},
        {"statement": "another cause not in the table", "kind": "confounder", "columns": []},
    ]
    found = [dict(h) for h in ws.get("hypotheses")]
    found[0]["inquiry"] = {**(found[0].get("inquiry") or {}), "rivals": rivals}
    ws.put("hypotheses", found, state.Actor.code)
    from logos_experiment_design.workbench import build
    from logos_experiment_design.workspace import hypothesis_of

    with bound_workspace(ws):
        build.rebuild(ctx, ws, hypothesis_of(ws, "H1"))

    def unanswered():
        return sorted(g["field"] for g in state.gaps_of(ws) if g["kind"] == "rival_without_column")

    def untested():
        return sorted(g["field"] for g in state.gaps_of(ws) if g["kind"] == "rival_not_tested")

    assert unanswered() == ["H1.rival2", "H1.rival3", "H1.rival4"]
    assert untested() == ["H1.rival1"]
    main = mapping(ws, "programs")["H1"]["covariates"]
    design = {
        "hypothesis_id": "H1",
        "name": "through_country",
        "change": "takes Country out of the adjustment",
        "covariates": [c for c in main if c != "Country"],
        "reason": "Shows whether the estimate moves when Country is not held fixed.",
        "rival": "Paid acts through Country",
        "predicts_hypothesis": "The estimate stays close to the planned one.",
        "predicts_rival": "The estimate shrinks toward zero.",
    }
    overlapping = {
        "unit": "points",
        "hypothesis": {"expected": 1.0, "low": 0.5},
        "rival": {"expected": 0.0, "low": -1.0, "high": 1.0},
    }
    refused = [
        {**design, "contrast": overlapping},
        {**design, "rival": "something else"},
        {**design, "predicts_rival": ""},
        {"hypothesis_id": "H1", "rival": "one site filled the table", "no_test_reason": "no"},
    ]
    for send in refused:
        assert "error" in fork(send)
    assert ws.get(state.FORKS) is None and ws.get("rival_untested") is None

    about_country = "The table does not establish whether country precedes pay."
    assert "error" not in fork(
        {"hypothesis_id": "H1", "rival": design["rival"], "no_test_reason": about_country}
    )
    assert "error" in fork({**design, "contrast": overlapping})
    assert assemble(ws).hypotheses[0]["rivals"][0]["test"] == {"none": about_country}

    distinct = {
        "unit": "points",
        "hypothesis": {"expected": 1.0, "low": 0.5},
        "rival": {"expected": 0.0, "low": -0.25, "high": 0.25},
    }
    told_contrast = fork({**design, "contrast": distinct})
    assert "error" not in told_contrast
    assert assemble(ws).hypotheses[0]["rivals"][0]["test"]["contrast"]["unit"] == "points"
    held = mapping(ws, "robustness")["H1"]["forks"][0]["rival"]["contrast"]
    assert held["rows"] == "confirmation" and held["rival"]["high"] == 0.25
    assert 0.5 < held["discrimination"]["power"] <= 1.0
    assert "error" not in fork(design)
    assert untested() == []
    said = "Rows of one table hold no column for the site that filled it."
    send = {"hypothesis_id": "H1", "rival": "one site filled the table", "no_test_reason": said}
    assert "error" not in fork(send)
    # a second rival answered by the same computation under another name keeps its own words
    again = {
        **design,
        "name": "same_again",
        "rival": "a third cause not in the table",
        "predicts_hypothesis": "The estimate does not depend on the cause.",
        "predicts_rival": "The estimate moves once the cause is proxied.",
        "purpose": "reported_only",
    }
    told = fork(again)
    assert "error" not in told and "purpose_set_by_code" in told
    assert unanswered() == ["H1.rival4"]

    plan = assemble(ws)
    held = {r["statement"]: r.get("test") for r in plan.hypotheses[0]["rivals"]}
    fork = next(
        f
        for f in plan.robustness["H1"]["forks"]
        if "through_country" in (f["name"], *f.get("also", []))
    )
    assert {r["statement"] for r in fork["rivals"]} == {
        "paid acts through Country",
        "a third cause not in the table",
    }
    assert fork["rival"] == fork["rivals"][0]
    assert (
        held["a third cause not in the table"]["experiment_id"] == fork["program"]["experiment_id"]
    )
    assert held["a third cause not in the table"]["predicts"]["rival"] == again["predicts_rival"]
    assert held["paid acts through Country"] == {
        "fork": fork["name"],
        "experiment_id": fork["program"]["experiment_id"],
        "predicts": {
            "hypothesis": design["predicts_hypothesis"],
            "rival": design["predicts_rival"],
        },
    }
    assert (fork["purpose"], fork["purpose_by"]) == ("rival_test", "agent")
    assert fork["reason"] == design["reason"]
    assert held["one site filled the table"] == {"none": said}
    assert "test" not in next(
        r for r in plan.hypotheses[0]["rivals"] if r["statement"].startswith("another")
    )
    from logos_analysis.program import program_sha256
    from logos_contract.artifacts import IndexedExperiment

    assert program_sha256(IndexedExperiment.model_validate(fork["program"])) in (
        plan_program_hashes(plan)
    )
