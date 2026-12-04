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
    snapshot = snapshot_of(ws)
    hypotheses = []
    for hid in hypothesis_ids(plan):
        hypothesis = hypothesis_of(plan, hid) or {}
        program = hypothesis.get("program") or {}
        exposures = set(hypothesis.get("exposure") or program.get("exposure") or [])
        outcomes = set(hypothesis.get("outcome") or program.get("outcome") or [])
        columns = exposures | outcomes | set(program.get("covariates") or [])
        stored = [n for n in found["nodes"] if n["hypothesis_id"] == hid]
        planned_forks = (plan.robustness.get(hid) or {}).get("forks") or []
        hypotheses.append(
            {
                "id": hid,
                "statement": hypothesis.get("statement"),
                "claim_type": hypothesis.get("claim_type"),
                "estimand": hypothesis.get("estimand"),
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
                "pair_fitness": [
                    {
                        "exposure": fit.exposure,
                        "outcome": fit.outcome,
                        "claim_ceiling": fit.claim_ceiling,
                        "support": fit.positivity.model_dump(mode="json"),
                        "timing": fit.timing.model_dump(mode="json"),
                    }
                    for fit in snapshot.pair_fitness
                    if fit.exposure in exposures and fit.outcome in outcomes
                ],
                "measurement_sensitivity": [
                    r.model_dump(mode="json")
                    for r in snapshot.sensitivity_requests
                    if r.column in columns
                ],
            }
        )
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


_HEAD_LIMITS = 6
_HEAD_CHARS = 2_500


def _clip(text: Any, size: int = 220) -> str:
    said = " ".join(str(text).split())
    return said if len(said) <= size else said[: size - 3].rsplit(" ", 1)[0] + "..."


def _predicts(told: Any) -> str:
    """What the hypothesis and the rival each predict, as the plan wrote them."""
    if isinstance(told, dict):
        return "; ".join(f"{who}: {told[who]}" for who in ("hypothesis", "rival") if told.get(who))
    return str(told)


def task_head(ws: Workspace) -> str:
    """The facts at the top of the task of an explore round, in the run language: for each
    hypothesis the results so far with their quantity, the comparisons and rivals not run yet with
    what each predicts, then what the dataset stage recorded as limits of the table and the columns
    whose time is not confirmed. They are facts the Engineer reads, never a list to work through."""
    found = view(ws)
    lines = ["Facts of this round (read the object investigation for the whole view):"]
    for h in found["hypotheses"]:
        lines.append(f"- {h['id']} ({h['claim_type']}): {_clip(h['statement'] or '')}")
        done = [
            f"{r['node_id']}: {r['estimate']['value']:.3g} ({r.get('quantity') or 'not stated'})"
            for r in h["results"]
            if r.get("estimate")
        ]
        if done:
            lines.append(f"  results so far: {_clip('; '.join(done), 600)}")
        for fit in h["pair_fitness"]:
            for field in ("support", "timing"):
                part = fit[field]
                if part.get("reason") and part.get("status") != "ok":
                    lines.append(f"  {field}: {_clip(part['reason'])}")
        for request in h["measurement_sensitivity"]:
            lines.append(f"  {request['column']}: {_clip(request['reason'])}")
        open_forks = [c["name"] for c in h["comparisons"] if c["run_as"] is None]
        if open_forks:
            lines.append(f"  planned comparisons not run: {', '.join(open_forks)}")
        for r in h["rivals"]:
            if r["run_as"] is None and r.get("predicts"):
                said = _clip(_predicts(r["predicts"]), 320)
                lines.append(f"  rival {r['id']} predicts: {said} (not run)")
            elif r.get("cannot_be_told_apart"):
                lines.append(f"  rival {r['id']}: {_clip(r['cannot_be_told_apart'])}")
    limits = [*found["table_limits"], *(r["text"] for r in found["limit_records"])]
    for text in list(dict.fromkeys(limits))[:_HEAD_LIMITS]:
        lines.append(f"- limit of the table: {_clip(text)}")
    unconfirmed = [
        c["column"] for c in found["when_columns_were_fixed"] if c["status"] != "confirmed"
    ]
    if unconfirmed:
        lines.append(
            f"- when these columns were fixed is not confirmed: {', '.join(unconfirmed[:12])}"
        )
    return "\n".join(lines)[:_HEAD_CHARS]
