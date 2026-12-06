"""The state of the plan as data, at the head of the task: for each hypothesis the measure and
order of its columns, each decision in force with who decided it, why and by what source, the
sizes code can offer as the smallest effect that matters, and what stays open.

The agent used to open "snapshot", "robustness", "tried_designs" and "workbench_gaps" one at a
time to learn these. Here they arrive once, as the records themselves and not as a summary of
them: every field the objects hold for these parts is kept, and the objects stay readable in
full."""

from __future__ import annotations

import json
from typing import Any

from logos_contract.handoff_decisions import (
    ADJUSTMENT_SET,
    COLUMN_TIME,
    COVARIATE_ROLE,
    EXPOSURE_FORM,
    FAMILY,
    MARGIN,
    ROWS_KEPT,
)
from logos_engine.harness import Workspace

from logos_experiment_design import ledger
from logos_experiment_design.workbench import state
from logos_experiment_design.workspace import hypotheses_of, mapping, variables_of

#: The kinds of record that state a part of a design or the order of a column.
_KINDS = (ADJUSTMENT_SET, EXPOSURE_FORM, ROWS_KEPT, FAMILY, MARGIN, COLUMN_TIME, COVARIATE_ROLE)
#: The fields of a dictionary row that fix how a column is measured and ordered.
_MEASURE = ("type", "measure", "unit", "order_coding")
_CLIP = 240


def _clip(text: str) -> str:
    return text if len(text) <= _CLIP else text[: _CLIP - 1] + "…"


def _columns(ws: Workspace, h: dict[str, Any]) -> dict[str, dict[str, Any]]:
    known = variables_of(ws)
    program = mapping(ws, "programs").get(h["id"]) or {}
    names = [*h["exposure"], *h["outcome"], *(program.get("covariates") or [])]
    return {
        n: {k: known[n][k] for k in _MEASURE if known[n].get(k) is not None}
        for n in dict.fromkeys(names)
        if n in known
    }


def _decisions(ws: Workspace, hid: str, columns: list[str]) -> list[dict[str, Any]]:
    found = []
    for r in ledger.records(ws):
        if r.kind not in _KINDS or r.status == "overruled":
            continue
        if r.subject != hid and not r.subject.startswith(f"{hid}:") and r.subject not in columns:
            continue
        found.append(
            {
                "id": r.id,
                "kind": r.kind,
                "subject": r.subject,
                "value": r.value,
                "by": r.by,
                "status": r.status,
                "reason": _clip(r.reason),
                "from": list(r.evidence_refs),
            }
        )
    return found


def _sizes(ws: Workspace, hid: str) -> dict[str, Any]:
    """The sizes set_margin may take for ``hid``, in the units of its question, with where each
    comes from; empty when none can be computed."""
    from logos_experiment_design.tools import margin  # noqa: PLC0415

    offered = margin.choices(None, ws, hid, margin.event_share(None, ws, hid))
    return {i: {"value": v, "source": words} for i, (v, words) in offered.items()}


def plan_state(ws: Workspace) -> dict[str, Any]:
    """The plan of every hypothesis as data (see the module's words)."""
    gaps = state.gaps_of(ws)
    out = {}
    for h in hypotheses_of(ws):
        hid = h["id"]
        columns = _columns(ws, h)
        out[hid] = {
            "columns": columns,
            "decisions": _decisions(ws, hid, list(columns)),
            "margin_sizes": _sizes(ws, hid),
            "open": [
                {"kind": g["kind"], "field": g["field"]}
                for g in gaps
                if g["field"] == hid or g["field"].startswith(f"{hid}.")
            ],
            "forks": [
                f["name"] for f in (mapping(ws, "robustness").get(hid) or {}).get("forks") or []
            ],
        }
    return out


def head(ws: Workspace) -> str:
    """The state as one compact block of JSON, for the head of the task."""
    body = json.dumps(plan_state(ws), ensure_ascii=False, separators=(",", ":"), default=str)
    return (
        "Plan state as data (decisions in force with who decided and why, the measure and order "
        "of each column, the sizes set_margin may take, what is open); the objects hold the "
        "rest:\n" + body + "\n\n"
    )
