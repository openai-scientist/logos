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
        ({}, True),  # positive control: a common cause in parts enters, as a proposal
        ({"fixed": {"answer": "cannot_tell", "sentence": REASON}}, False),
        ({"contested": True}, False),
        # fixed before the exposure on a checked passage, its role cannot tell: the exploration
        # rows relate it to both ends, so it enters as a stated premise, and the design without
        # it stays a locked comparison
        ({"standing": "WorkExp"}, True),
    ],
)
def test_an_agents_parts_place_a_column_in_the_main_program_only_uncontested(
    tmp_path, change, enters
):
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


def test_the_lock_tool_needs_the_researchers_sentence(tmp_path):
    ctx, ws, _ = _built(tmp_path)
    result = world.call(ctx, ws, "lock_plan")
    assert result["error"] == TEACH_BACK_MISSING
    assert ws.get("lock") is None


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


def test_the_lock_question_never_offers_more_replies_than_a_question_may_hold(tmp_path):
    from logos_engine.harness import bound_workspace as bound

    from logos_experiment_design.tools.lock import lock_options, order_columns

    ctx, ws, _ = _built(tmp_path)
    world.open_timeline(ws, "Country", "Age")
    world.judge_unplaced(ws, "Country", "Age")
    with bound(ws):
        assert len(order_columns(ws)[0]) == 2  # positive control: two columns are open
        assert 2 <= len(lock_options(None)) <= 3
