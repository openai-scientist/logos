"""The investigation view of an explore round: for each hypothesis, what the tree holds so far, in
one place, with the facts that bear on how far it can be read. The Engineer reads it with
``read_object`` at any point of the session, and the round's task points to it.

It holds facts and no judgement: each result with the quantity it returns, its rows and the test
its p-value comes from; the diagnostics the registry computed for the planned analysis; the plan's
comparisons and rivals with what each predicts and whether a node already ran it; and what the
dataset stage recorded as limits of the table (including when each column was fixed). Nothing in
it says what to do next or whether the work is complete."""

from __future__ import annotations

from typing import Any

from logos_engine.harness import Workspace

from logos_execution import quantity, rivals, tree
from logos_execution.workspace import hypothesis_ids, hypothesis_of, plan_of, snapshot_of

KEY = "investigation"
_MAX_TIMELINE = 40


def _result(public: dict[str, Any], stored: dict[str, Any], language: str) -> dict[str, Any]:
    out: dict[str, Any] = {
        "node_id": public["node_id"],
        "stage": public["stage"],
        "status": public["status"],
        **({"comparison": stored["fork"]} if stored.get("fork") else {}),
    }
    if public["estimate"] is not None:
        out["estimate"] = {
            k: public["estimate"].get(k) for k in ("value", "ci_low", "ci_high", "n_used")
        }
        out["p_bh"] = public["p_bh"]
        out["quantity"] = quantity.short(public.get("quantity"), language)
        out["p_from"] = quantity.p_basis_words(public.get("quantity"), language)
    if public["error"]:
        out["error"] = public["error"]
    return out


def _checks(stored: dict[str, Any]) -> list[dict[str, Any]]:
    """The checks a node computed: the registry's of the planned analysis, and the held-out
    measures of a node of code."""
    diagnostics = stored.get("diagnostics") or {}
    checks = [
        {k: c.get(k) for k in ("check", "value", "bad")}
        for c in diagnostics.get("checks") or []
        if isinstance(c, dict)
    ]
    held_out = {
        k: diagnostics[k]
        for k in ("overlap_outside_share", "smd_max", "outcome_cv_loss")
        if diagnostics.get(k) is not None
    }
    return [*checks, *([{"held_out": held_out}] if held_out else [])]


def _rivals(plan: Any, hid: str, stored: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for rid, hypothesis, rival in rivals.numbered(plan):
        if hypothesis["id"] != hid:
            continue
        told = rival.get("test") or {}
        ran = next(
            (n["node_id"] for n in stored if told.get("fork") and n.get("fork") == told["fork"]),
            None,
        )
        out.append(
            {
                "id": rid,
                **{k: v for k, v in rival.items() if k != "test"},
                "predicts": told.get("predicts"),
                "comparison": told.get("fork"),
                "cannot_be_told_apart": told.get("none"),
                "run_as": ran,
            }
        )
    return out


def _timeline(ws: Workspace) -> list[dict[str, Any]]:
    timeline = snapshot_of(ws).timeline
    if timeline is None:
        return []
    return [
        {"column": name, "tier": claim.value, "status": claim.status}
        for name, claim in list(timeline.columns.items())[:_MAX_TIMELINE]
    ]


def view(ws: Workspace, _stored: Any = None) -> dict[str, Any]:
    """The view, computed from the tree and the plan as they stand."""
    plan, found = plan_of(ws), tree.state(ws)
    language = found["language"]
    public = {n["node_id"]: n for n in tree.resolved(ws)}
    hypotheses = []
    for hid in hypothesis_ids(plan):
        hypothesis = hypothesis_of(plan, hid) or {}
        program = hypothesis.get("program") or {}
        stored = [n for n in found["nodes"] if n["hypothesis_id"] == hid]
        planned_forks = (plan.robustness.get(hid) or {}).get("forks") or []
        hypotheses.append(
            {
                "id": hid,
                "program": {
                    "experiment_id": program.get("experiment_id"),
                    "outcome": program.get("outcome"),
                    "exposure": program.get("exposure"),
                    "adjusted_for": program.get("covariates"),
                    "population": program.get("population") or None,
                },
                "results": [_result(public[n["node_id"]], n, language) for n in stored],
                "checks": {
                    n["node_id"]: checks for n in stored if (checks := _checks(n)) and n["ok"]
                },
                "comparisons": [
                    {
                        "name": f["name"],
                        "run_as": next(
                            (n["node_id"] for n in stored if n.get("fork") == f["name"]), None
                        ),
                    }
                    for f in planned_forks
                ],
                "rivals": _rivals(plan, hid, stored),
            }
        )
    snapshot = snapshot_of(ws)
    return {
        "rows": found["rows"],
        "hypotheses": hypotheses,
        "table_limits": list(snapshot.table_limits),
        "limit_records": [
            {"kind": r.kind, "subject": r.subject, "text": r.text} for r in snapshot.limit_records
        ],
        "when_columns_were_fixed": _timeline(ws),
        "tree_limits": tree.gaps(ws),
    }
