"""The looks of the session: read an object, and read what code computed of a main result after the
unseal (the second computation, the diagnostics, the power and the evidence state). A look changes
nothing and computes no new estimate: the numbers are the ones the runner and the judge made, and
each tool names the computation it read (``observe``)."""

from __future__ import annotations

import json
from typing import Any

from logos_analysis.finding import computation_state
from logos_engine import Tool, observe
from logos_engine.harness import Workspace
from logos_tables.power import normal_power, normal_shift
from pydantic import BaseModel, Field

from logos_execution import explore, handoff, investigation, tree
from logos_execution.report.evidence import evidence_of
from logos_execution.tools.common import refuse
from logos_execution.workspace import AGENT_VIEWS, hypothesis_of, plan_of, sealed

#: The most characters of one object a read returns; a longer one comes in parts.
READ_CHARS = 12_000
#: The objects the session writes itself, shown as stored, beside the views of the stage.
VIEWS = {
    **AGENT_VIEWS,
    "tree": explore.shown,
    "findings": lambda ws, value: value,
    "agent_questions": lambda ws, value: value,
    "session_end": lambda ws, value: value,
}
#: Views computed from the tree and the plan as they stand, which no object stores; an explore
#: round reads them.
COMPUTED = {investigation.KEY}
_POWER_TARGET = 0.8


class ReadArgs(BaseModel):
    name: str = Field("", description="One object to read; use names to read several.")
    names: list[str] = Field(
        default_factory=list, description="Several objects to read in one call, from the list."
    )
    offset: int = Field(0, ge=0, description="Where to start, for the next part of a long object.")
    key: str | None = Field(None, description="One entry within a single named object.")


class HypothesisArgs(BaseModel):
    hypothesis_id: str = Field(description="A hypothesis of the plan; its main program is read.")


class PowerArgs(HypothesisArgs):
    effect: float | None = Field(
        None,
        description="An effect, on the scale of the main estimate, whose power you want; leave it "
        "out to read the smallest effect the rows detect with 80% power.",
    )


def _computed(ws: Workspace, name: str) -> bool:
    return name in COMPUTED and tree.explore_round(ws)


def evidence_view(ws: Workspace, name: str) -> Any:
    if _computed(ws, name):
        return VIEWS[name](ws, None)
    if name in VIEWS and (value := ws.get(name)) is not None:
        return VIEWS[name](ws, value)
    if tree.explore_round(ws):
        return next((node for node in tree.resolved(ws) if node["node_id"] == name), None)
    return None


def _read_one(ws: Workspace, name: str, offset: int, key: str | None = None) -> dict[str, Any]:
    computed = _computed(ws, name)
    value = ws.get(name) if name in VIEWS else None
    if value is None and not computed:
        listed = sorted(n for n in ws.names() if n in VIEWS)
        if tree.explore_round(ws):
            listed = sorted({*listed, *COMPUTED})
        return {"error": f"no object named {name!r} is written", "objects": listed}
    shown = VIEWS[name](ws, value)
    if key is not None:
        if not isinstance(shown, dict) or key not in shown:
            keys = sorted(shown) if isinstance(shown, dict) else []
            return {"error": f"no entry named {key!r} in {name!r}", "keys": keys}
        shown = shown[key]
    text = json.dumps(shown, ensure_ascii=False, default=str)
    end = offset + READ_CHARS
    return {
        "name": name,
        "version": None if computed else ws.history(name)[-1],
        "value": text[offset:end],
        **({"truncated": True, "next_offset": end, "total": len(text)} if end < len(text) else {}),
    }


def read_object_tool(ws: Workspace) -> Tool[Any]:
    def run(ctx: Any, args: ReadArgs) -> dict[str, Any]:
        # no object name holds a comma, so "a, b" names two; name and names are read together
        given = list(
            dict.fromkeys(part.strip() for n in [args.name, *args.names] for part in n.split(","))
        )
        given = [n for n in given if n]
        if args.key is not None:
            if len(given) != 1:
                return {"error": "name one object when selecting an entry with key"}
            return _read_one(ws, given[0], args.offset, args.key)
        if len(given) <= 1 and not args.names:
            return _read_one(ws, given[0] if given else args.name, args.offset)
        return {"objects": [_read_one(ws, n, 0) for n in given]}

    return Tool(
        "read_object",
        "Read the latest version of workspace objects by name: one with name, or several in one "
        "call with names. Use key to read one entry of an object. When the answer says truncated, "
        "read it again alone with next_offset as the offset.",
        ReadArgs,
        run,
        memo=False,
        read_only=True,
    )


def _main(ws: Workspace, hid: str) -> tuple[dict[str, Any], str] | str:
    """The hypothesis and the id of its main program, or the reason there is none."""
    hypothesis = hypothesis_of(plan_of(ws), hid)
    if hypothesis is None:
        return f"{hid} is not a hypothesis of the plan"
    return hypothesis, hypothesis["program"]["experiment_id"]


def _open(ws: Workspace) -> str | None:
    if sealed(ws):
        return "the results are sealed until request_unseal succeeds"
    if ws.get("verdicts") is None:
        return "the results are open but not judged yet; request_unseal judges them"
    return None


def _verdict_of(ws: Workspace, experiment_id: str) -> dict[str, Any] | None:
    return next(
        (v for v in handoff.layered_verdicts(ws) if v.get("experiment_id") == experiment_id), None
    )


def recompute_tool(ws: Workspace) -> Tool[Any]:
    def run(ctx: Any, args: HypothesisArgs) -> dict[str, Any]:
        if reason := _open(ws):
            return refuse(reason)
        found = _main(ws, args.hypothesis_id)
        if isinstance(found, str):
            return refuse(found)
        _, eid = found
        result = handoff.all_results(ws).get(eid)
        entries = (ws.get("replicator") or {}).get("entries") or []
        rerun = [e for e in entries if e["entry_id"].removesuffix("-amended") == eid]
        observe("computation", [eid])
        return {
            "experiment_id": eid,
            "computations": computation_state(result),
            "second_path": (result or {}).get("second_path"),
            "rerun": rerun,
        }

    return Tool(
        "recompute",
        "Read how many independent computations stand behind the main result of a hypothesis: "
        "the second path (a separate implementation from the raw file) and the rerun of the "
        "program with its hash. One computation is stated as computed once, never as confirmed.",
        HypothesisArgs,
        run,
        memo=False,
        read_only=True,
    )


def diagnostics_tool(ws: Workspace) -> Tool[Any]:
    def run(ctx: Any, args: HypothesisArgs) -> dict[str, Any]:
        if reason := _open(ws):
            return refuse(reason)
        found = _main(ws, args.hypothesis_id)
        if isinstance(found, str):
            return refuse(found)
        _, eid = found
        result = handoff.all_results(ws).get(eid)
        if result is None:
            return refuse(f"{eid} has no result: its run status says why (the object verdicts)")
        observe("computation", [eid])
        return {"experiment_id": eid, "diagnostics": result.get("diagnostics") or []}

    return Tool(
        "diagnostics",
        "Read the checks of the main result of a hypothesis (overlap, balance, fit, the "
        "permutation p and the others), each with whether it is bad. A bad check bears on how far "
        "the estimate can be read; it changes no verdict by itself.",
        HypothesisArgs,
        run,
        memo=False,
        read_only=True,
    )


def power_tool(ws: Workspace) -> Tool[Any]:
    def run(ctx: Any, args: PowerArgs) -> dict[str, Any]:
        if reason := _open(ws):
            return refuse(reason)
        found = _main(ws, args.hypothesis_id)
        if isinstance(found, str):
            return refuse(found)
        hypothesis, eid = found
        estimate = (handoff.all_results(ws).get(eid) or {}).get("estimate")
        alpha = (hypothesis.get("decision_rule") or {}).get("alpha")
        if not estimate or alpha is None:
            return refuse(f"{eid} has no estimate or the plan has no test level: no power to read")
        se = (estimate["ci_high"] - estimate["ci_low"]) / (2 * 1.959964)
        if se <= 0:
            return refuse(f"{eid} has a standard error of zero: no power to read")
        shown: dict[str, Any] = {
            "experiment_id": eid,
            "alpha": alpha,
            "standard_error": se,
            "smallest_effect_at_80_percent_power": normal_shift(_POWER_TARGET, alpha) * se,
            "approximation": "normal: the effect over the standard error of the estimate",
        }
        if args.effect is not None:
            shown["effect"] = args.effect
            shown["power"] = normal_power(abs(args.effect) / se, alpha)
        observe("computation", [eid])
        return shown

    return Tool(
        "power",
        "The power of the test of the main result of a hypothesis, from the standard error of its "
        "estimate (a normal approximation, code's): the smallest effect the rows detect with 80% "
        "power, and the power at an effect you name. It is a reading of the design, never of a "
        "result.",
        PowerArgs,
        run,
        memo=False,
        read_only=True,
    )


def evidence_state_tool(ws: Workspace) -> Tool[Any]:
    def run(ctx: Any, args: HypothesisArgs) -> dict[str, Any]:
        if reason := _open(ws):
            return refuse(reason)
        found = _main(ws, args.hypothesis_id)
        if isinstance(found, str):
            return refuse(found)
        _, eid = found
        verdict = _verdict_of(ws, eid)
        result = handoff.all_results(ws).get(eid)
        observe("computation", [eid])
        return {
            "experiment_id": eid,
            "evidence_state": evidence_of(verdict, result, eid),
            "verdict": (verdict or {}).get("verdict"),
            "execution_status": (verdict or {}).get("execution_status"),
            "assessment": (verdict or {}).get("assessment"),
        }

    return Tool(
        "evidence_state",
        "What the evidence of the run lets a reader say of one hypothesis, in one of nine states "
        "with its cause (not tested, execution error, diagnostics failed, computed once, "
        "computations differ, not enough evidence, not supported, contradicted, supported). It is "
        "a fourth field beside the run status, the verdict and the claim assessment, and replaces "
        "none of them.",
        HypothesisArgs,
        run,
        memo=False,
        read_only=True,
    )
