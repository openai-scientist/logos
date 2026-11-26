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


def _standing_before(tmp_path, column):
    """A workbench run in which no default, confounder or timeline holds ``column``, and an
    earlier stage's agent placed it before the exposure on a checked passage while the role it
    gave it for the pair is cannot tell (it could not say whether the column changes either end);
    the design is then built again."""
    from logos_contract.handoff_decisions import (
        COLUMN_TIME,
        COVARIATE_ROLE,
        Decision,
        RolePart,
        RoleParts,
        TimePart,
        role_of,
        role_subject,
    )
    from logos_engine.decisions import OBJECT

    from logos_experiment_design.workbench import build
    from logos_experiment_design.workspace import hypothesis_of

    hypothesis_set = world.set_dict()
    for h in hypothesis_set["hypotheses"]:
        h["confounders"] = []
    ctx, ws, _ = _built(tmp_path, hypothesis_set=hypothesis_set, drop_default=("H1",))
    world.open_timeline(ws, column)
    h1 = hypothesis_of(ws, "H1")
    passage = "passage:document:codebook.pdf"
    no, unsure = RolePart(answer="no", sentence="s"), RolePart(answer="cannot_tell", sentence="s")
    parts = RoleParts(
        exposure_changes_it=no,
        outcome_changes_it=no,
        it_changes_exposure=unsure,
        it_changes_outcome=unsure,
        fixed=TimePart(answer="before", sentence="s", source=passage),
    )
    at = "2026-01-01T00:00:00Z"
    held = [
        Decision(
            id=f"column_time:{column}#1",
            kind=COLUMN_TIME,
            subject=column,
            value="before",
            by="agent",
            reason=f"{column}: recorded at the first contact.",
            evidence_refs=[passage],
            status="standing",
            stage="dataset",
            at=at,
        ),
        Decision(
            id=f"covariate_role:{role_subject(h1['exposure'][0], h1['outcome'][0], column)}#1",
            kind=COVARIATE_ROLE,
            subject=role_subject(h1["exposure"][0], h1["outcome"][0], column),
            value=role_of(parts),
            by="agent",
            reason="the parts",
            status="proposed",
            stage="hypothesis",
            at=at,
            parts=parts,
        ),
    ]
    assert role_of(parts) == "cannot_tell"
    records = [*(ws.get(OBJECT) or []), *(d.model_dump(mode="json") for d in held)]
    ws.put(OBJECT, records, state.Actor.code)
    with bound_workspace(ws):
        build.rebuild(ctx, ws, h1)
    return ctx, ws, [column]


@pytest.mark.parametrize(
    ("change", "enters"),
    [
        # a common cause in parts is a proposal the researcher has not confirmed: it stays out
        ({}, False),
        ({"fixed": {"answer": "cannot_tell", "sentence": REASON}}, False),
        ({"contested": True}, False),
        # positive control: fixed before the exposure on a checked passage, its role cannot tell:
        # the exploration rows relate it to both ends, so it enters as a stated premise, and the
        # design without it stays a locked comparison
        ({"standing": "WorkExp"}, True),
    ],
)
def test_an_agents_parts_alone_never_place_a_column_in_the_main_program(tmp_path, change, enters):
    from logos_contract.handoff_decisions import COLUMN_TIME, COVARIATE_ROLE, in_force, role_subject

    from logos_experiment_design import ledger, timing
    from logos_experiment_design.workspace import hypothesis_of, mapping

    if column := change.get("standing"):
        ctx, ws, columns = _standing_before(tmp_path, column)
    else:
        column = "Country"
        ctx, ws, columns = _open_country(tmp_path, "")
        parts = {**PARTS, **{k: v for k, v in change.items() if k != "contested"}}
        h1 = hypothesis_of(ws, "H1")
        if change.get("contested"):
            ledger.write(
                ws,
                kind=COVARIATE_ROLE,
                subject=role_subject(h1["exposure"][0], h1["outcome"][0], "Country"),
                value="contested",
                by="agent",
                reason="two readings of its parts disagree",
            )
        reason = "Country is a common cause."
        send = {"hypothesis_id": "H1", "covariates": columns, "reason": reason}
        result = world.call(ctx, ws, "set_adjustment", **send, order_parts={"Country": parts})
        assert "error" not in result
    assert (column in mapping(ws, "programs")["H1"]["covariates"]) is enters
    # S4: the order the main program rests on stays the agent's, never confirmed
    order = in_force(ledger.records(ws), COLUMN_TIME, column)
    assert order is None or (order.by, order.status) in {
        ("agent", "proposed"),
        ("agent", "standing"),
    }
    with bound_workspace(ws):
        without = [f for f in timing.code_forks(ws, "H1") if column not in f["program"].covariates]
    if change.get("standing"):
        # the design without it is a locked comparison of the kind the verdict rule reads
        assert [f["comparison"] for f in without if f.get("column") == column] == [
            timing.COLUMN_KIND
        ]


@pytest.mark.parametrize(
    ("word", "answers", "unbarred", "enters", "limit"),
    [
        # the researcher ruled it before the exposure and the agent cannot tell whether it changes
        # the exposure: it enters on the agent's set and the plan states the part as a limit
        ("before", {"it_changes_exposure": "cannot_tell"}, True, True, True),
        (
            "before",
            {"it_changes_exposure": "cannot_tell", "fixed": "cannot_tell"},
            True,
            True,
            True,
        ),
        # controls: a part that says the exposure changes it (a step) stays barred on an agent's
        # word; the researcher's own order still places it; a column the exposure could have
        # changed (recorded after it) is never in the main program
        ("before", {"exposure_changes_it": "yes"}, False, True, False),
        ("changed", {"it_changes_exposure": "cannot_tell"}, False, False, False),
    ],
)
def test_a_column_ruled_before_the_exposure_enters_with_its_unsure_part_as_a_limit(
    tmp_path, word, answers, unbarred, enters, limit
):
    from logos_contract.handoff_decisions import (
        COVARIATE_ROLE,
        RolePart,
        RoleParts,
        TimePart,
        parts_words,
        role_of,
        role_subject,
    )

    from logos_experiment_design import ledger
    from logos_experiment_design.workspace import hypothesis_of, mapping

    ctx, ws, columns = _open_country(tmp_path, word)
    h1 = hypothesis_of(ws, "H1")
    said = {
        "exposure_changes_it": "no",
        "outcome_changes_it": "no",
        "it_changes_exposure": "yes",
        "it_changes_outcome": "yes",
        "fixed": "before",
        **answers,
    }
    parts = RoleParts(
        **{k: RolePart(answer=said[k], sentence="s") for k in list(said)[:4]},
        fixed=TimePart(answer=said["fixed"], sentence="s"),
    )
    ledger.write(
        ws,
        kind=COVARIATE_ROLE,
        subject=role_subject(h1["exposure"][0], h1["outcome"][0], "Country"),
        value=role_of(parts),
        by="agent",
        reason=parts_words(parts),
        parts=parts,
    )
    send = {"hypothesis_id": "H1", "covariates": columns, "reason": "Country is a common cause."}
    result = world.call(ctx, ws, "set_adjustment", **send, order_parts={"Country": PARTS})
    held = (mapping(ws, "programs").get("H1") or {}).get("covariates") or []
    assert ("Country" in held) is enters
    if word == "before":
        assert (ledger.role_problem(ws, "H1", "Country") is None) is unbarred
    from logos_experiment_design.plan import assemble

    unsure = [g["field"] for g in assemble(ws).open_gaps if g["kind"] == "column_role_unsure"]
    assert ("H1.Country" in unsure) is limit
    if not enters and "error" not in result:
        assert "Country" in result["not_in_main_program"]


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
