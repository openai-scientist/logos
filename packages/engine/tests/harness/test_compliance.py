"""Does a component that calls a model use the harness the way the harness is meant to be used?

The report lists what each component still does outside the harness: a tool with no declared
rules, an object with no view, a question with no header, a model call outside ``calls`` and no
budgets. It never fails for a component whose upgrade has not come; it prints the list
(``pytest -s``). For the Dataset stage it is a ratchet: the open violations are exactly the ones
named below, so a new violation fails, and a violation put right must be taken off the list.

Scope: the stages that declare a ``HarnessSpec``, the oversight service (``PiHarness``) and the
discovery pipeline. The writing stage is the team's and is only counted. The report also names
every concept that is called a rule.
"""

from __future__ import annotations

import importlib
import re
import sys
from pathlib import Path

import pytest

from logos_engine.harness import HarnessSpec, system_of

ROOT = Path(__file__).resolve().parents[4]
CALL_SITE = re.compile(r"\brun_(?:call|call_blocking|agent|agent_blocking)\(")
STAGES = {
    "dataset": "logos_dataset.engine",
    "hypothesis": "logos_hypothesis.engine",
    "experiment_design": "logos_experiment_design.engine",
    "execution": "logos_execution.engine",
}
#: The model calls of the Dataset stage that are not yet declared ``calls`` (file: call sites), and
#: its tools that carry no ``ToolRule``. Each is a violation the stage has yet to put right; a fix
#: removes its line here.
DATASET_OPEN_CALLS: dict[str, int] = {}
DATASET_TOOLS_WITHOUT_RULES = 0
#: What the experiment design stage still does outside the harness, each with its reason. Its views,
#: budgets, calls and question frame are in place; a fix removes its line, a new violation fails.
EXD_OPEN = [
    "tools without declared rules: 21 (their hard rules sit in the system prompt and in the "
    "checks of the contract items; the tool descriptions do not repeat them)",
    "checkpoint headers: 21 actions have none, because a header switches the action's question "
    "to the framed options, which would change the question every researcher already meets",
]
OVERSIGHT = ROOT / "services" / "oversight" / "src" / "logos_oversight"
DISCOVERY = ROOT / "packages" / "discovery" / "src" / "logos_discovery"
#: What the oversight service still does outside the harness, each with its reason. A fix removes
#: its line; a new violation fails the test.
OVERSIGHT_OPEN = [
    "agent loop outside the harness: agent.py: 1 (the PI is one agent with its own tools and "
    "guards, run on the engine's run_agent; it is not a stage)",
    "tools without rule records: the PI's tools state no HarnessRule; their guards enforce in "
    "code and answer the agent with an observation",
]
#: The same for the discovery pipeline: nothing is open.
DISCOVERY_OPEN: list[str] = []


def _spec(name: str, monkeypatch) -> HarnessSpec | None:
    """The ``HarnessSpec`` a stage builds, or None when it cannot be loaded here."""
    try:
        module = importlib.import_module(STAGES[name])
    except ImportError:
        return None
    if hasattr(module, "harness_spec"):
        built = module.harness_spec()
        return built if isinstance(built, HarnessSpec) else None
    # A stage with only ``build_spec`` may change the engine spec it gets (``replace``), so the
    # real conversion runs and the ``HarnessSpec`` is caught on its way in.
    seen: list[HarnessSpec] = []
    convert = getattr(module, "to_engine_spec", None)
    if convert is None:
        return None
    monkeypatch.setattr(module, "to_engine_spec", lambda h: (seen.append(h), convert(h))[1])
    try:
        module.build_spec()
    except Exception:  # noqa: BLE001 - a report must not die on one stage
        return None
    return seen[-1] if seen else None


def _call_sites(folder: Path) -> dict[str, int]:
    found: dict[str, int] = {}
    for path in sorted(folder.rglob("*.py")):
        count = len(CALL_SITE.findall(path.read_text(encoding="utf-8")))
        if count:
            found[path.name] = count
    return found


def violations_of(spec: HarnessSpec) -> list[str]:
    """What one ``HarnessSpec`` does outside the harness."""
    found = []
    if not spec.views_only:
        found.append("objects: an agent may read an object that has no view (views_only is off)")
    if spec.budgets is None:
        found.append("budgets: none declared")
    without_rules = [t.tool.name for t in spec.tools if "Hard rules" not in t.tool.description]
    if without_rules:
        found.append(f"tools without declared rules: {len(without_rules)}")
    for declared in spec.calls:
        if not declared.rules:
            found.append(f"call {declared.name}: no rules")
        elif not all(f"- {r.text}" in system_of(declared, "x") for r in declared.rules):
            found.append(f"call {declared.name}: a rule is missing from its prompt")
    for action, checkpoint in spec.checkpoints.items():
        if not all((checkpoint.decides, checkpoint.why, checkpoint.if_approved, checkpoint.risk)):
            found.append(f"checkpoint {action}: a part is empty")
        if not 0 < len(checkpoint.header) <= 12:
            found.append(f"checkpoint {action}: no header of at most 12 characters")
    for tool in spec.tools:
        if tool.action in spec.actions and tool.action not in spec.checkpoints:
            found.append(f"action {tool.action}: no checkpoint")
    if not 0 < len(spec.stage_review_header or "") <= 12 and spec.stage_review:
        found.append("stage review: no header")
    return found


def test_the_dataset_stage_uses_the_harness_as_it_is_meant_to_be_used(monkeypatch):
    spec = _spec("dataset", monkeypatch)
    assert spec is not None, "the Dataset stage must load"
    found = [v for v in violations_of(spec) if not v.startswith("tools without declared rules")]
    assert found == []
    assert len(spec.calls) == 6 and all(c.rules and c.fallback for c in spec.calls)
    missing = [t.tool.name for t in spec.tools if "Hard rules" not in t.tool.description]
    assert len(missing) == DATASET_TOOLS_WITHOUT_RULES, missing
    assert _call_sites(ROOT / "stages" / "dataset" / "src") == DATASET_OPEN_CALLS


def test_the_experiment_design_stage_leaves_exactly_the_violations_named_above(monkeypatch):
    spec = _spec("experiment_design", monkeypatch)
    assert spec is not None, "the experiment design stage must load"
    found = violations_of(spec)
    rules = [v for v in found if v.startswith("tools without declared rules")]
    headers = [v for v in found if "no header of at most 12 characters" in v]
    assert [v for v in found if v not in rules + headers] == []
    assert rules == ["tools without declared rules: 21"]
    assert len(headers) == 21
    assert _call_sites(ROOT / "stages" / "experiment-design" / "src") == {}
    assert EXD_OPEN[0].startswith(rules[0]) and EXD_OPEN[1].startswith("checkpoint headers: 21")


def test_the_dataset_stage_declares_what_the_harness_runs_and_starts_no_pool_of_its_own(
    monkeypatch,
):
    spec = _spec("dataset", monkeypatch)
    assert spec is not None
    # a derived object the harness computes, a budget it enforces, a fan-out it runs
    assert {d.name for d in spec.derives} >= {"description", "screening"}
    assert spec.budgets is not None and spec.budgets.stage_s and spec.budgets.call_s
    assert all(c.timeout_s for c in spec.calls if c.name in ("describe", "draft_map"))
    own = []
    for path in sorted((ROOT / "stages" / "dataset" / "src").rglob("*.py")):
        text = path.read_text(encoding="utf-8", errors="ignore")
        if re.search(r"ThreadPoolExecutor|asyncio\.Semaphore|asyncio\.gather", text):
            own.append(path.name)
    assert own == []


def oversight_violations() -> list[str]:
    """What the oversight service does outside the harness, from its source."""
    found = []
    text = {p.name: p.read_text(encoding="utf-8") for p in sorted(OVERSIGHT.glob("*.py"))}
    own = [n for n, t in text.items() if re.search(r"^class (Rule|ToolRule)\b", t, re.MULTILINE)]
    if own:
        found.append(f"own rule concept: {own}")
    sites = _call_sites(OVERSIGHT)
    calls = {
        name: len(re.findall(r"\brun_(?:call|call_blocking)\(", text[name]))
        for name in sites
        if re.search(r"\brun_(?:call|call_blocking)\(", text[name])
    }
    if calls:
        found.append(f"model calls outside `calls`: {calls}")
    agents = {
        name: len(re.findall(r"\brun_(?:agent|agent_blocking)\(", text[name])) for name in sites
    }
    agents = {name: count for name, count in agents.items() if count}
    if agents:
        found.append(
            f"agent loop outside the harness: {', '.join(f'{n}: {c}' for n, c in agents.items())} "
            "(the PI is one agent with its own tools and guards, run on the engine's run_agent; "
            "it is not a stage)"
        )
    if not any("ToolRule" in t or "HarnessRule" in t for n, t in text.items() if n == "tools.py"):
        found.append(
            "tools without rule records: the PI's tools state no HarnessRule; their guards "
            "enforce in code and answer the agent with an observation"
        )
    if "def budgets_of" not in text["harness.py"]:
        found.append("budgets: none declared")
    if "emit_span" not in text["agent.py"]:
        found.append("spans: the agent loop emits none")
    return found


def discovery_violations() -> list[str]:
    """What the discovery pipeline does outside the harness, from its source."""
    pipeline = (DISCOVERY / "pipeline.py").read_text(encoding="utf-8")
    found = []
    if sites := len(CALL_SITE.findall(pipeline)):
        found.append(f"model calls outside `calls`: {sites}")
    if "call_blocking(" not in pipeline:
        found.append("no declared call is made")
    for fan_out in re.findall(r"ThreadPoolExecutor\(", pipeline):
        if "emit_span(" not in pipeline:
            found.append(f"a parallel request with no span ({fan_out})")
    prompts = (DISCOVERY / "prompts.py").read_text(encoding="utf-8")
    if "CallSpec(" not in prompts or "HarnessRule(" not in prompts:
        found.append("calls without rule records")
    return found


def test_the_oversight_service_leaves_exactly_the_violations_named_above():
    assert oversight_violations() == OVERSIGHT_OPEN


def test_the_discovery_pipeline_leaves_no_violation():
    assert discovery_violations() == DISCOVERY_OPEN == []


def test_the_oversight_ratchet_sees_a_violation_when_there_is_one(tmp_path, monkeypatch):
    """The scan finds an own rule class and a one-shot model call when one is put in the source."""
    import shutil

    folder = tmp_path / "logos_oversight"
    shutil.copytree(OVERSIGHT, folder, ignore=shutil.ignore_patterns("__pycache__", "prompts"))
    with (folder / "notes.py").open("a", encoding="utf-8") as handle:
        handle.write("\n\nclass Rule:\n    pass\n\n\nasync def x(ctx):\n    run_call(ctx)\n")
    monkeypatch.setattr(sys.modules[__name__], "OVERSIGHT", folder)
    found = oversight_violations()
    assert any(v.startswith("own rule concept") for v in found)
    assert any(v.startswith("model calls outside `calls`") for v in found)


def _rule_concepts() -> list[str]:
    found = []
    for path in sorted(ROOT.glob("**/src/**/*.py")):
        if ".claude" in path.parts and path.parts.count(".claude") > 1:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for match in re.finditer(r"^class (Rule|ToolRule)\b", text, re.MULTILINE):
            found.append(f"{match.group(1)} in {path.relative_to(ROOT).as_posix()}")
    return found


def test_the_report_of_every_component_that_calls_a_model(monkeypatch, capsys):
    lines = ["COMPLIANCE REPORT (a violation outside the Dataset stage fails nothing yet)"]
    for name in STAGES:
        spec = _spec(name, monkeypatch)
        if spec is None:
            lines.append(f"- {name}: the spec could not be loaded here")
            continue
        lines += [f"- {name}: {v}" for v in violations_of(spec)] or [f"- {name}: none"]
        sites = _call_sites(ROOT / "stages" / name.replace("_", "-") / "src")
        lines.append(f"- {name}: model calls outside harness `calls`: {sum(sites.values())}")
    writing = _call_sites(ROOT / "stages" / "writing" / "src")
    lines.append(f"- writing (the team's, no HarnessSpec): model calls: {sum(writing.values())}")
    lines += [f"- oversight (PiHarness): {v}" for v in oversight_violations()] or [
        "- oversight (PiHarness): none"
    ]
    lines += [f"- discovery (pipeline.py): {v}" for v in discovery_violations()] or [
        "- discovery (pipeline.py): none"
    ]
    lines.append("- concepts called a rule: " + "; ".join(_rule_concepts()))
    with capsys.disabled():
        print("\n" + "\n".join(lines))
    assert any(line.startswith("- concepts called a rule") for line in lines)


@pytest.mark.parametrize("name", ["hypothesis", "experiment_design", "execution"])
def test_a_stage_that_has_not_been_upgraded_is_reported_not_failed(name, monkeypatch):
    spec = _spec(name, monkeypatch)
    if spec is not None:
        assert isinstance(violations_of(spec), list)


def test_a_stage_that_changes_its_engine_spec_after_conversion_is_still_loaded(monkeypatch):
    pytest.importorskip("logos_hypothesis.engine")
    assert _spec("hypothesis", monkeypatch) is not None
