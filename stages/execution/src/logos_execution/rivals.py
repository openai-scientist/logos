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

from logos_analysis import rival_contrast
from logos_engine.harness import Workspace

from logos_execution import programs
from logos_execution.workspace import mapping, plan_of, put

KEY = "rival_tests"
DESIGNED, EVALUE, NOT_TESTABLE, GAP = "designed", "evalue", "not_testable", "gap"
COMPUTED_ONCE = "a test after the unseal runs one computation; no second path checks it"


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
    unmeasured = rival.get("kind") == "confounder" and not rival.get("columns")
    if "fork" in told:
        results = mapping(ws, "results")
        main = programs.main_program(plan_of(ws), hid).experiment_id
        planned = (results.get(main) or {}).get("estimate")
        if planned is None:
            return {**entry, "test": GAP, "reason": "the main program has no estimate to compare"}
        result = results.get(told["experiment_id"])
        if result is None:
            return {**entry, "test": GAP, "reason": "the locked test has no result to read"}
        contrast = told.get("contrast")
        interval = (result.get("estimate") or {}) if contrast else {}
        # a contrast read on the exploration rows is not this result's to judge
        read = (
            rival_contrast.reading(contrast, interval["ci_low"], interval["ci_high"])
            if contrast and contrast["rows"] == "confirmation" and "ci_low" in interval
            else None
        )
        return {
            **entry,
            "test": DESIGNED,
            "fork": told["fork"],
            "experiment_id": told["experiment_id"],
            "predicts": told["predicts"],
            # the region of the locked contrast the interval fell in; a reading of this test only,
            # apart from the verdict and the claim, and absent when the plan locked no regions
            **({"contrast": contrast, "region": read} if read else {}),
            "planned": planned,
            "result": {k: result[k] for k in ("estimate", "not_computed") if k in result},
            # a fork has the second path only when it ran one; otherwise it is computed once
            **(
                {"second_path": result["second_path"]["status"]}
                if result.get("second_path")
                else {"computed_once": COMPUTED_ONCE}
            ),
        }
    found = mapping(ws, "evalues").get(hid) if unmeasured else None
    if "none" in told:
        # the agent's reason stands, and the E-value of an unmeasured cause stays beside it
        return {
            **entry,
            "test": NOT_TESTABLE,
            "reason": told["none"],
            # absent when the design stage's own agent gave the reason
            **({"by": told["by"]} if told.get("by") else {}),
            **({"evalue": found} if found and "gap" not in found else {}),
        }
    if unmeasured:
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


def numbered(plan: Any):
    """Each rival of the plan with the id its test carries, in plan order: ``(id, hypothesis,
    rival)``."""
    number = 0
    for hypothesis in plan.hypotheses:
        for rival in hypothesis.get("rivals") or []:
            number += 1
            yield f"{hypothesis['id']}.rival{number}", hypothesis, rival


def run_rival_tests(ws: Workspace) -> None:
    """Write the object ``rival_tests``: one entry for each rival of each hypothesis of the plan,
    in plan order. A plan that names no rival gives an empty list."""
    found: list[dict[str, Any]] = []
    for _, hypothesis, rival in numbered(plan_of(ws)):
        found.append(_rival_test(ws, hypothesis, dict(rival), len(found) + 1))
    put(ws, KEY, found)
