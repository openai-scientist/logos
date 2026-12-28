"""The contract every kind of Workspace keeps with the platform, checked on the kinds
whose agent works in phases."""

import ast
import tomllib
from pathlib import Path

import pytest
from logos_data.phase_plan import PhasePlan, Row, unknown

from management.workspace import kinds

COVERED = ("data", "question", "execution")


def _plan(name: str) -> PhasePlan:
    kind = kinds.kind_of(name)
    assert isinstance(kind.plan, PhasePlan), f"{name} declares no PhasePlan"
    return kind.plan


@pytest.mark.parametrize("name", COVERED)
def test_a_kind_declares_its_phases_on_the_shared_engine_and_the_agent_reads_them(name):
    plan = _plan(name)
    assert kinds.kind_of(name).phases is not None, "the platform reaches its record for its phases"
    assert len(plan.keys) == len(set(plan.keys))


@pytest.mark.parametrize("name", COVERED)
def test_every_exit_condition_is_operational_with_a_plain_hint(name):
    """An exit says the phase's output is there and sound, with what to do while it is not.
    How good the final result is, is graded by the kind's benchmark in eval/, not here."""
    plan = _plan(name)
    for phase in plan.phases:
        assert phase.value.strip() and phase.roles.code and phase.roles.researcher
        keys = [e.key for e in phase.exits]
        assert len(keys) == len(set(keys))
        assert all(e.text.strip() and e.hint.strip() for e in phase.exits)


@pytest.mark.parametrize("name", COVERED)
def test_the_kernel_reads_state_readiness_and_the_agent_text_the_same_way(name):
    plan = _plan(name)
    rows = {p.key: Row({e.key: unknown("nothing read") for e in p.exits}) for p in plan.phases}
    out = plan.progress(rows, plan.first)
    assert [p["key"] for p in out] == plan.keys
    assert all(c["state"] == "unknown" and not c["met"] for p in out for c in p["exit"])
    assert plan.guidance in plan.now_text(out)


#: Where each kind's agent tools are defined.
TOOL_SOURCES = {"data": "data", "question": "question", "execution": "execution"}
#: The kernel's tools a phase may own in any kind: the final review a Run hands on through.
SHARED_TOOLS = ("final_review.py",)


def _tool_names(name: str) -> set[str]:
    """The names of the functions the kind's package and the shared toolkits define: its tools
    among them."""
    root = Path(kinds.__file__).parent
    paths = [*(root / TOOL_SOURCES[name]).rglob("*.py"), *(root / f for f in SHARED_TOOLS)]
    return {
        node.name
        for path in paths
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }


@pytest.mark.parametrize("name", COVERED)
def test_the_phases_are_steps_with_their_minimum_and_the_tools_of_its_work(name):
    """The phases are steps: each says what it cannot be left without (exploring the data
    is left with its open patterns as limitations), and the tools it owns are tools of the kind
    (a misspelt name would leave a tool free in every phase)."""
    plan = _plan(name)
    defined = _tool_names(name)
    for phase in plan.phases:
        held = any(e.minimum for e in phase.exits)
        assert held or (name, phase.key) == ("data", "explore"), f"{phase.key} has no minimum"
        assert set(phase.tools) <= defined, f"{phase.key}: {set(phase.tools) - defined}"


#: Where the application is put together: the one list of the kinds, and the router.
COMPOSITION = {"every_kind", "router"}
KIND_PACKAGES = tuple(f"management.workspace.{k}" for k in kinds.NAMES)


def _of_a_kind(node: ast.AST) -> list[str]:
    """The packages of the kinds an import statement names."""
    if isinstance(node, ast.ImportFrom) and node.module and not node.level:
        named = [node.module, *(f"{node.module}.{a.name}" for a in node.names)]
    elif isinstance(node, ast.Import):
        named = [a.name for a in node.names]
    else:
        return []
    return [n for n in named if any(n == p or n.startswith(f"{p}.") for p in KIND_PACKAGES)]


def test_the_kernel_reaches_into_no_kind_package():
    """Inside a function too: a hidden import is the same dependency."""
    found = {
        (path.stem, name)
        for path in Path(kinds.__file__).parent.glob("*.py")
        if path.stem not in COMPOSITION
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        for name in _of_a_kind(node)
    }
    assert found == set()


def test_the_import_rule_lists_every_shared_module():
    root = Path(__file__).parents[3]
    rules = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    (rule,) = [
        c for c in rules["tool"]["importlinter"]["contracts"]
        if c["name"] == "The shared code of the Workspaces imports no Workspace"
    ]  # fmt: skip
    shared = {p.stem for p in Path(kinds.__file__).parent.glob("*.py")} - {"__init__"}
    assert set(rule["source_modules"]) == {f"management.workspace.{name}" for name in shared}
    assert set(rule["forbidden_modules"]) == set(KIND_PACKAGES)
