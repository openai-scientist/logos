"""A tool waits for the screening only when it reads or writes what the screening writes. The tools
that touch none of it go on while the screening computes, so the question that follows them is not
held back by the table."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import pytest
from logos_engine.harness import bound_workspace

from logos_dataset import engine, screen
from logos_dataset.tools import dataset_tools
from tests.support import as_researcher, mapped, prepared

#: What the screening, and the rules between columns it searches first, read and write.
READ_BY_THE_SCREENING = frozenset(
    {"findings", "anomalies", "skipped_checks", "data_checks", "cross_rules"}
)
WRITTEN_BY_THE_SCREENING = READ_BY_THE_SCREENING | {
    "data_card",
    "profile",
    "cleaning_recipe",
    "plan_requirements",
}
SCREENING = screen.DERIVED

#: The tools that read and write none of it, and the arguments of one call of each.
FREE = {
    "confirm_key_meaning": lambda ws: {"column": _key(ws)},
    "set_source_attributes": lambda ws: {
        "measurement": "self_report",
        "design": "cross_section",
        "sampling": "self_selected",
        "larger_set": "all the users of a site",
        "represents": "unknown",
        "source": "model",
    },
    "confirm_source_attributes": lambda ws: {},
}


def _key(ws) -> str:
    return next(r["column"] for r in ws.get("dictionary") if r.get("role") == "key")


@contextmanager
def _touched(ws) -> Iterator[tuple[set[str], set[str]]]:
    """The objects read and written by whatever runs inside."""
    reads: set[str] = set()
    writes: set[str] = set()
    real_get, real_put = ws.get, ws.put

    def get(name):
        reads.add(name)
        return real_get(name)

    def put(name, value, actor):
        writes.add(name)
        return real_put(name, value, actor)

    ws.get, ws.put = get, put
    try:
        yield reads, writes
    finally:
        del ws.get, ws.put


def _run_tool(ctx, ws, name: str, args: dict) -> set[str]:
    """What the tool ``name`` touches of the objects of the screening, in one call."""
    held = next(t for t in dataset_tools() if t.tool.name == name)
    with bound_workspace(ws), as_researcher():
        screen.settle(ctx, ws)  # the screening is recorded before the call, as the loop leaves it
        with _touched(ws) as (reads, writes):
            held.tool.run(ctx, held.tool.args(**args))  # type: ignore[operator]
    return (reads & READ_BY_THE_SCREENING) | (writes & WRITTEN_BY_THE_SCREENING)


@pytest.fixture
def stage(tmp_path):
    ctx, ws = prepared(tmp_path)
    mapped(ctx, ws)
    return ctx, ws


@pytest.mark.parametrize("name", sorted(FREE))
def test_a_tool_that_goes_on_beside_the_screening_touches_nothing_it_writes(stage, name):
    ctx, ws = stage
    assert _run_tool(ctx, ws, name, FREE[name](ws)) == set()


@pytest.mark.parametrize("name", sorted(FREE))
def test_that_tool_does_not_wait_for_the_screening_but_still_for_the_description(name):
    needs = {ht.tool.name: ht.needs for ht in engine._tools()}[name]
    assert SCREENING not in needs
    assert engine.DESCRIPTION.name in needs  # it reads the dictionary the description writes


#: Tools that still wait, measured on one call that reaches their work: each reads or writes what
#: the screening writes, so none of them can leave its wait.
MUST_WAIT = {
    "set_dictionary_row": lambda ws: {
        "rows": [{"column": _numeric(ws), "min": 0, "rule_source": "file"}]
    },
    "accept_fitness": lambda ws: {},
}


def _numeric(ws) -> str:
    return next(
        r["column"]
        for r in ws.get("dictionary")
        if r.get("type") == "numeric" and r.get("role") != "key"
    )


@pytest.mark.parametrize("name", sorted(MUST_WAIT))
def test_a_tool_that_reads_the_findings_or_the_checks_keeps_its_wait(stage, name):
    ctx, ws = stage
    if name == "accept_fitness":  # a verdict needs the source attributes first
        held = next(t for t in dataset_tools() if t.tool.name == "set_source_attributes")
        attributes = FREE["set_source_attributes"](ws)
        with bound_workspace(ws), as_researcher():
            held.tool.run(ctx, held.tool.args(**attributes))  # type: ignore[operator]
    touched = _run_tool(ctx, ws, name, MUST_WAIT[name](ws))
    assert touched, f"{name} touches nothing the screening writes: it could leave its wait"
    assert SCREENING in {ht.tool.name: ht.needs for ht in engine._tools()}[name]


def test_the_check_finds_what_a_tool_that_must_wait_touches(stage):
    """Positive control: a tool that reads the checks is caught by the same matcher and waits."""
    ctx, ws = stage
    held = next(t for t in dataset_tools() if t.tool.name == "propose_check")
    rule = {"kind": "range", "columns": ["Pay"], "params": {"min": 1}, "source_mark": "model"}
    with bound_workspace(ws), _touched(ws) as (reads, writes):
        held.tool.run(ctx, held.tool.args(checks=[{**rule, "id": "pay_floor"}]))  # type: ignore[operator]
    assert (reads & READ_BY_THE_SCREENING) and "data_checks" in writes
    assert SCREENING in {ht.tool.name: ht.needs for ht in engine._tools()}["propose_check"]
