"""The check of a protocol: the fields of its claim type, and for a causal claim no exposure or
covariate measured after the outcome. Code writes every protocol."""

from __future__ import annotations

from typing import Any

from logos_engine.harness import Workspace

from logos_experiment_design.workspace import PROTOCOL_FIELDS, hypothesis_of, mapping, timeline_of


def protocol_problems(ws: Workspace, hid: str, fields: dict[str, Any] | None) -> list[str]:
    hypothesis = hypothesis_of(ws, hid)
    if hypothesis is None:
        return [f"{hid}: it is not a hypothesis of the set"]
    if fields is None:
        return [f"{hid}: it has no protocol"]
    claim = hypothesis["claim_type"]
    wanted = PROTOCOL_FIELDS[claim]
    found = [
        f"{hid}: protocol.{name} is empty ({claim} claims need {name})"
        for name in wanted
        if not str(fields.get(name) or "").strip()
    ]
    found += [
        f"{hid}: protocol.{name} is not a field of a {claim} protocol"
        for name in fields
        if name not in wanted
    ]
    if claim == "causal":
        program = mapping(ws, "programs").get(hid) or {}
        covariates = program.get("covariates", hypothesis["covariates"])
        timeline = timeline_of(ws)
        after = [
            v
            for v in (*hypothesis["exposure"], *covariates)
            if timeline.after_any(v, hypothesis["outcome"])
        ]
        if after:
            found.append(
                f"{hid}: {', '.join(after)} is measured after the outcome and cannot be an "
                "exposure or covariate of a causal claim"
            )
    return found
