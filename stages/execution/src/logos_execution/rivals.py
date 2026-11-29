"""The test of each rival explanation the plan names, read right after the unseal.

The design stage names, for a rival of a hypothesis, the test that tells it from the hypothesis: a
comparison design (a fork of the plan, locked with it and run with the other programs) and what
each explanation predicts it will show, or its reason that the table cannot tell them apart. This
module writes, for each rival, what the plan holds and the result of the locked design; it
computes nothing of its own:

- a rival with a designed test: that design's result beside the main result, with the predictions;
- a rival the plan says the table cannot tell from the hypothesis: the design stage's reason;
- a confounder that names no column and has no test: the E-value of the main estimate, which code
  computed with the verdicts;
- any other rival: the plan holds no test for it, and the entry says so.

The result of a designed test is the one the run computed with the sealed results, so it is read
as any other result of the plan; it bears on no verdict, grade, flag or assessment."""

from __future__ import annotations

from typing import Any

from logos_engine.harness import Workspace

from logos_execution import programs
from logos_execution.workspace import mapping, plan_of, put

KEY = "rival_tests"
DESIGNED, EVALUE, NOT_TESTABLE, GAP = "designed", "evalue", "not_testable", "gap"


def _rival_test(
    ws: Workspace, hypothesis: dict[str, Any], rival: dict[str, Any], number: int
) -> dict[str, Any]:
    hid = hypothesis["id"]
    entry: dict[str, Any] = {
        "id": f"{hid}.rival{number}",
        "hypothesis_id": hid,
        "analysis": "rival",
        "rival": rival,
    }
    told = rival.get("test") or {}
    if "fork" in told:
        results = mapping(ws, "results")
        planned = (results.get(programs.main_program(plan_of(ws), hid).experiment_id) or {}).get(
            "estimate"
        )
        result = results.get(told["experiment_id"])
        if result is None or planned is None:
            return {**entry, "test": GAP, "reason": "the locked test has no result to read"}
        return {
            **entry,
            "test": DESIGNED,
            "fork": told["fork"],
            "experiment_id": told["experiment_id"],
            "predicts": told["predicts"],
            "planned": planned,
            "result": {k: result[k] for k in ("estimate", "not_computed") if k in result},
        }
    if "none" in told:
        return {**entry, "test": NOT_TESTABLE, "reason": told["none"]}
    if rival.get("kind") == "confounder" and not rival.get("columns"):
        found = mapping(ws, "evalues").get(hid)
        if not found:
            return {**entry, "test": GAP, "reason": "the main result has no E-value"}
        if "gap" in found:
            return {**entry, "test": GAP, "reason": f"no E-value: {found['gap']}"}
        return {**entry, "test": EVALUE, "evalue": found}
    return {
        **entry,
        "test": GAP,
        "reason": "the plan holds no test that tells it from the hypothesis",
    }


def run_rival_tests(ws: Workspace) -> None:
    """Write the object ``rival_tests``: one entry for each rival of each hypothesis of the plan,
    in plan order. A plan that names no rival gives an empty list."""
    found: list[dict[str, Any]] = []
    for hypothesis in plan_of(ws).hypotheses:
        for rival in hypothesis.get("rivals") or []:
            found.append(_rival_test(ws, hypothesis, dict(rival), len(found) + 1))
    put(ws, KEY, found)
