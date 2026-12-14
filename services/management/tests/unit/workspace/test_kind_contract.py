"""The contract every kind of Workspace keeps with the platform, checked on every kind
the registry declares. A kind that does not meet a clause yet is listed with why (``xfail``), so
the gap stays in view and closing it turns the test green; a new gap fails at once."""

import ast
from pathlib import Path

import pytest
from logos_data.phase_plan import PhasePlan, Row, unknown

from management.workspace import kinds

#: The kinds this round of the contract covers: the data, question and Execution Workspaces.
COVERED = ("data", "question", "execution")
NOT_YET: dict[str, str] = {}


def _plan(name: str) -> PhasePlan:
    kind = kinds.kind_of(name)
    if kind.plan is None and name in NOT_YET:
        pytest.xfail(NOT_YET[name])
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
def test_the_phases_are_steps_each_with_a_minimum_and_the_tools_of_its_work(name):
    """The phases are done in order: each says what it cannot be left without, and the tools it
    owns are tools of the kind (a misspelt name would leave a tool free in every phase)."""
    plan = _plan(name)
    defined = _tool_names(name)
    for phase in plan.phases:
        assert any(e.minimum for e in phase.exits), f"{phase.key} has no minimum"
        assert set(phase.tools) <= defined, f"{phase.key}: {set(phase.tools) - defined}"


#: Where the kernel still reaches into a kind's package: each is a gap of the contract to close
#: (the kind gives it through the registry instead). The list only shrinks.
KERNEL = ("turns", "runs", "runs_routes", "links", "ask", "evidence", "objects", "context",
          "record", "exposure", "models", "model_lease", "phases", "phases_routes")  # fmt: skip
KNOWN = {
    ("exposure", "management.workspace.data.store"),
    ("runs", "management.workspace.data"),
    ("runs_routes", "management.workspace.data"),
    ("runs_routes", "management.workspace.data.lifecycle_routes"),
    ("runs_routes", "management.workspace.data.routes"),
    ("runs_routes", "management.workspace.data.tables"),
    ("turns", "management.workspace.data.agent"),
    ("turns", "management.workspace.data.sandbox"),
}
KIND_PACKAGES = tuple(
    f"management.workspace.{k}" for k in ("data", "question", "design", "explore", "execution")
)


def test_the_kernel_reaches_into_no_kind_package_beyond_the_known_gaps():
    root = Path(kinds.__file__).parent
    found = set()
    for module in KERNEL:
        tree = ast.parse((root / f"{module}.py").read_text(encoding="utf-8"))
        for node in tree.body:  # module level only: a lazy import in a function is the registry's
            if (
                isinstance(node, ast.ImportFrom)
                and node.module
                and node.module.startswith(KIND_PACKAGES)
            ):
                found.add((module, node.module))
    assert found == KNOWN
