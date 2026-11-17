"""In a workbench run the agent reaches every design tool of the stage; the guard refuses only where
a boundary needs it and names it, and every gap points to an action the agent can take."""

from __future__ import annotations

import ast
import inspect
import re
from pathlib import Path

from logos_engine.harness import bound_workspace

from logos_experiment_design.tools import design_tools
from logos_experiment_design.workbench import state
from tests.support import world
from tests.workbench.test_agent_choices import _asked_about_us
from tests.workbench.test_design import _built

# -- what the gaps and the guard point the agent to ---------------------------------------------

_NAME = r"[a-z]+(?:_[a-z]+)+"


def _refused_names(texts, ws) -> dict[str, str]:
    """Each tool a text names that the guard of a workbench run refuses, with the text."""
    from logos_experiment_design.guards import workbench_guard
    from logos_experiment_design.tools import ACTIONS

    by_tool = {t.tool.name: t.action for t in design_tools()}
    found = {}
    with bound_workspace(ws):
        for text in texts:
            for name in set(re.findall(_NAME, text)) & set(by_tool) - {"lock_plan"}:
                if workbench_guard(ACTIONS[by_tool[name]], {}) is not None:
                    found[name] = text
    return found


def _sentences(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and " " in node.value
    ]


def test_every_gap_names_only_actions_the_agent_can_take_in_a_workbench_run(tmp_path):
    """The words of every gap the workbench writes (each sentence of its modules and of the
    reminders at the lock) and the gaps of a built run name no tool the guard refuses."""
    from logos_experiment_design import guards
    from logos_experiment_design.workbench import prompt

    ctx, ws, _ = _asked_about_us(tmp_path)
    folder = Path(prompt.__file__).parent
    written = [s for path in sorted(folder.glob("*.py")) for s in _sentences(path)]
    reminders = [
        node.value
        for node in ast.walk(ast.parse(inspect.getsource(guards._unasked)))
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
    ]
    stored = [g["text"] for g in state.stored_gaps(ws)]
    assert any("set_population" in text for text in stored), "the run has a gap to act on"
    assert _refused_names([*written, *reminders, *stored], ws) == {}
    # positive control: a gap that points at a refused action is caught
    pointing = ["H1: add a filter on Country with set_program"]
    assert _refused_names(pointing, ws) == {"set_program": pointing[0]}


def test_the_guard_refuses_only_where_a_boundary_needs_it_and_names_it(tmp_path):
    from logos_experiment_design.guards import WORKBENCH_REFUSED, workbench_guard
    from logos_experiment_design.tools import ACTIONS

    _, ws, _ = _built(tmp_path)
    opened = {
        "set_population",
        "set_negative_control",
        "set_fork",
        "lock_covariates",
        "rehearse",
        "set_aside",
        "set_external_validation",
        "record_premortem",
        "record_student_forecasts",
        "confirm_timing",
        "ask_margin",
    }
    by_tool = {t.tool.name: t.action for t in design_tools()}
    with bound_workspace(ws):
        for name in sorted(opened):
            assert workbench_guard(ACTIONS[by_tool[name]], {}) is None, f"the guard refuses {name}"
        for action, reason in WORKBENCH_REFUSED.items():
            assert workbench_guard(ACTIONS.get(action) or _pinned(action), {}) == reason
    # each refusal says why: the researcher's part (S4) or a whole object code writes again
    assert "S4" in WORKBENCH_REFUSED["experiment_design.set_decision_rule"]
    assert "lost" in WORKBENCH_REFUSED["experiment_design.set_program"]
    # every tool a refusal points to is open
    assert _refused_names(WORKBENCH_REFUSED.values(), ws) == {}
    # positive control: outside a workbench run the guard refuses none of them
    (tmp_path / "repair").mkdir()
    _, repair = world.world(tmp_path / "repair")
    with bound_workspace(repair):
        for action in WORKBENCH_REFUSED:
            assert workbench_guard(ACTIONS.get(action) or _pinned(action), {}) is None


def _pinned(name: str):
    from logos_contract.actions import ActionGroup, ActionType

    return ActionType(name=name, group=ActionGroup.pinned)
