"""After the researcher approved a selection, the review it rests on stays as it is: a stopping rule
that a limit left unmet is a recorded gap with no repair task, and no step rewrites or locks the
protocol again."""

from typing import Any

import pytest
from logos_contract.actions import ActionGroup, ActionType
from logos_engine.budget import TokenBudget
from logos_engine.harness import Actor, ItemState, Workspace, bound_workspace, evaluate

from logos_hypothesis import engine
from logos_hypothesis.evidence.protocol import (
    ACCEPT_PROTOCOL,
    DRAFT_PROTOCOL,
    FROZEN,
    frozen_after_selection,
)
from logos_hypothesis.evidence.search import SEARCH
from logos_hypothesis.settings import HypothesisSettings

CAP = 1000
SHARE = 0.4


class Ctx:
    def __init__(self, spent: int) -> None:
        self.settings = HypothesisSettings(search_budget_share=SHARE)
        self.budget = TokenBudget(CAP, name="stage", used=spent)
        self.writes: dict[str, Any] = {}

    def write(self, name: str, value: Any) -> None:
        self.writes[name] = value


def _screen(record_id: str) -> dict[str, Any]:
    return {"record_id": record_id, "include": True, "protocol_version": 1}


def _live_state(spent: int, selected: bool = True) -> Workspace:
    """The review of the live run at the selection: one answered round, its records screened and
    included, cards of them, and the set the researcher approved."""
    ws = Workspace(Ctx(spent))  # type: ignore[arg-type]
    ws.put(
        "limits",
        {
            "saturation_k": 2,
            "min_screened": 1,
            "max_search_rounds": 3,
            "search_budget_share": SHARE,
        },
        Actor.code,
    )
    ws.put("protocol", {"version": 1, "locked": True}, Actor.agent)
    ws.put("search_log", [{"round": 1, "hits": 3, "source": "openalex"}], Actor.agent)
    ws.put("records", [{"record_id": r, "found_in_round": 1} for r in "abc"], Actor.agent)
    ws.put("screening", [_screen(r) for r in "abc"], Actor.agent)
    ws.put("cards", [{"card_id": f"card-{r}", "record_id": r} for r in "abc"], Actor.agent)
    if selected:
        ws.put("selected_set", {"ids": ["H1"], "primary": "H1", "dropped": []}, Actor.agent)
    return ws


def _stopping_status(ws: Workspace) -> Any:
    [stopping] = [item for item in engine.CONTRACT if item.key == "stopping"]
    return evaluate([stopping], ws, {})["stopping"]


def test_a_spent_search_budget_makes_the_unmet_stopping_rule_a_gap_with_no_repair_task() -> None:
    ws = _live_state(spent=int(CAP * SHARE) + 1)
    status = _stopping_status(ws)
    # not red, so the loop opens no repair task for it
    assert status.state is ItemState.not_applicable
    assert "only one round was answered" in status.reason
    assert "spent more than 40% of its tokens" in status.reason
    assert status.reason.endswith(engine.STOPPING_GAP)
    assert f"stopping: {status.reason}" in engine._stage_gaps(ws)


def test_positive_control_with_budget_left_the_stopping_rule_still_asks_for_a_round() -> None:
    ws = _live_state(spent=0)
    status = _stopping_status(ws)
    assert status.state is ItemState.red
    assert "a second round needs a search string that has not run" in status.reason
    assert not any(gap.startswith("stopping:") for gap in engine._stage_gaps(ws))


@pytest.mark.parametrize(
    "action", [DRAFT_PROTOCOL, ActionType(name=ACCEPT_PROTOCOL, group=ActionGroup.object_drafting)]
)
def test_after_the_approved_selection_no_step_rewrites_or_locks_the_protocol(action) -> None:
    ws = _live_state(spent=int(CAP * SHARE) + 1)
    before = {name: ws.get(name) for name in ("protocol", "screening", "cards")}
    with bound_workspace(ws):
        refusal = frozen_after_selection(action, {})
    assert refusal == FROZEN
    # the refusal says what to do instead
    assert "cannot_repair" in refusal and "basis question or theory" in refusal
    assert {name: ws.get(name) for name in before} == before


def test_the_frozen_protocol_is_part_of_the_stage_guards() -> None:
    assert frozen_after_selection in engine.build_harness().guards


def test_positive_control_before_a_selection_the_protocol_may_be_amended() -> None:
    ws = _live_state(spent=0, selected=False)
    with bound_workspace(ws):
        assert frozen_after_selection(DRAFT_PROTOCOL, {}) is None


def test_the_frozen_protocol_leaves_other_actions_alone() -> None:
    ws = _live_state(spent=0)
    with bound_workspace(ws):
        assert frozen_after_selection(SEARCH, {}) is None
