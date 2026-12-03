"""The second computation of an analysis written in free code.

A registry program has a second path in ``logos_recompute``. Code the Engineer wrote has none, so
its confirmatory result stood alone. Here another agent of the same model, in a context of its own,
rewrites the analysis from the locked specification alone (``workspace.specification_of``): it never
sees the first code, its notes, its estimate or any result, and no tool of its own reads the
workspace. It debugs on the exploration rows with the same runner the Engineer uses and commits
one code, which runs once on the confirmation rows and waits sealed in the envelope like the first.

After the unseal ``search.keep_released`` compares the two released estimates in code
(``second_path.compare_estimates``): ``equal`` is "agreed", ``differs`` is "computations differ",
and a second agent that committed nothing leaves the result "computed once" with the cause. The
record says ``independent_agent_same_model``: two code paths, one model, so errors the model makes
in both are not caught.

It runs synchronously right after the first code's confirm run holds a sealed result, so the
agent's session and the unseal wait for it; it never blocks the run on its failure."""

from __future__ import annotations

import json
from typing import Any, Literal

from logos_engine import (
    AgentLimits,
    BudgetExhausted,
    Finish,
    ProviderUnavailable,
    RunInterrupted,
    StageCapReached,
    Tool,
    run_agent_blocking,
)
from logos_engine.context import RunContext
from logos_engine.harness import Workspace
from pydantic import BaseModel, Field

from logos_execution import search
from logos_execution.tools.common import number_refusal, refuse
from logos_execution.workspace import hypothesis_of, limits_of, plan_of, put, specification_of

AGENT = "second_path"
#: The node id of the second code is the first's, with this ending.
SUFFIX = "-S5"
#: A pause or a provider outage ends the step as it ends any other; a spent budget ends only the
#: second agent's session, and the first computation stands as computed once.
_SUSPENDING = (RunInterrupted, ProviderUnavailable)
_BUDGET = (BudgetExhausted, StageCapReached)

SYSTEM_PROMPT = """\
You are the second analyst of a locked analysis. Another analyst, whom you never see, wrote the
analysis of the same specification and ran it once on the confirmation rows. You know neither their
code nor their method nor their result, and no result of the confirmation rows is shown to you: you
rewrite the analysis from the specification alone, in the way you read it, so that two separate
pieces of code can be compared.

Read the specification: the claim, its estimand, the outcome, the exposure, the covariates, the
population, the transforms and the dictionary of the columns. Where it leaves a choice open, take
the most direct reading of it and say which in the note. try_code runs your code on the exploration
rows and returns the runner's estimate there or the error (its type, line and phase): use it to
make the code run and to check that it does what the specification says. Do not tune it toward a
value; the exploration estimate is only a check that the code works. commit_code commits one code:
it runs once on the confirmation rows, its result stays sealed, and you see only whether it held.
Commit once. Finish with reason "committed" after a commit that held, or "cannot" with the reason
in the note when you cannot write code that runs. Write the note without a number."""


class CodeArgs(BaseModel):
    code: str = Field(max_length=200_000, description="Analysis code. " + search.CODE_CONTRACT)
    extra_columns: list[str] = Field(
        default_factory=list,
        description="Columns of the dataset, beyond those of the main program, the code reads.",
    )


class Ended(BaseModel):
    reason: Literal["committed", "cannot"]
    note: str = Field(
        "",
        max_length=400,
        description="Which reading of the specification you took where it left a choice, or why "
        "you cannot go on. It holds no number.",
    )


def _second(ws: Workspace, node_id: str) -> dict[str, Any]:
    commit = next(c for c in search.state(ws)["commits"] if c["node_id"] == node_id)
    return dict(commit.get("second") or {})


def _keep(ws: Workspace, first: str, **changes: Any) -> dict[str, Any]:
    """Write ``changes`` into the record of the second computation of the approach ``first``."""
    found = search.state(ws)
    commit = next(c for c in found["commits"] if c["node_id"] == first)
    commit["second"] = {**(commit.get("second") or {}), **changes}
    put(ws, search.KEY, found)
    return commit["second"]


def _tools(ws: Workspace, node_id: str, program: dict[str, Any]) -> list[Tool[Any]]:
    first = search.node_of(ws, node_id)["code_sha256"]
    version = search.node_of(ws, node_id).get("input_version")

    def try_code(ctx: RunContext, args: CodeArgs) -> dict[str, Any]:
        if _second(ws, node_id).get("code_sha256"):
            return refuse("your code is committed; there is nothing more to try")
        try:
            ran = search.explore_run(
                ctx, ws, program, args.code, tuple(args.extra_columns), version
            )
        except search.Refused as refused:
            return refuse(str(refused))
        return {k: v for k, v in ran.items() if k != "support"} | {
            "next": "commit_code once it runs and does what the specification says"
        }

    def commit_code(ctx: RunContext, args: CodeArgs) -> dict[str, Any]:
        if _second(ws, node_id).get("code_sha256"):
            return refuse("you committed already; commit once")
        digest = search.sha256_of(args.code)
        extra = tuple(args.extra_columns)
        try:
            bound = search.input_sha256(ctx, ws, program, extra, version)
            entry_id, receipt = search.post_commit(ctx, ws, node_id + SUFFIX, digest, bound)
            _keep(
                ws,
                node_id,
                node_id=node_id + SUFFIX,
                code=args.code,
                code_sha256=digest,
                same_code=digest == first,
                extra_columns=list(extra),
                entry_id=entry_id,
                committed_at=receipt.received_at,
                confirm={"status": "pending"},
            )
            confirm = search.run_confirm(ctx, ws, program, args.code, extra, version)
        except search.Refused as refused:
            _keep(ws, node_id, refusal=str(refused)[:300])
            return refuse(str(refused))
        _keep(ws, node_id, confirm=confirm)
        return {
            "ok": confirm["status"] == "held",
            "confirm": {k: v for k, v in confirm.items() if k != "entry_id"},
            "next": "finish with reason committed" if confirm["status"] == "held" else "finish",
        }

    return [
        Tool(
            "try_code",
            "Run code on the exploration rows only and get the runner's estimate there, or its "
            "error as type, line and phase. Never the confirmation rows.",
            CodeArgs,
            try_code,
            memo=False,
            mutates=True,
        ),
        Tool(
            "commit_code",
            "Commit this code, once. It runs once on the confirmation rows and its result stays "
            "sealed in the Platform's envelope; you learn only whether it held.",
            CodeArgs,
            commit_code,
            memo=False,
            mutates=True,
        ),
    ]


def _problems(ws: Workspace, node_id: str):
    def check(ended: Ended, trace: Any) -> list[str]:
        problems = []
        if ended.note and (reason := number_refusal(ws, ended.note)):
            problems.append(reason)
        if ended.reason == "cannot" and not ended.note.strip():
            problems.append("say in note why you cannot go on")
        if ended.reason == "committed" and not _second(ws, node_id).get("code_sha256"):
            problems.append("no code is committed: call commit_code, or finish with cannot")
        return problems

    return check


def _cause(ws: Workspace, node_id: str, stopped: str, note: str) -> str | None:
    """Why no second result is held, or None when one is."""
    second = _second(ws, node_id)
    confirm = second.get("confirm") or {}
    if second.get("same_code"):
        return "same code as the first computation: not independent"
    if confirm.get("status") == "held":
        return None
    if second.get("refusal"):
        return f"second_agent_failed: {second['refusal']}"
    if confirm.get("status") == "pending":
        return "second_agent_failed: its confirm run gave no answer in time"
    if confirm.get("status") == "failed":
        return f"second_agent_failed: its confirm run failed ({confirm.get('failure')})"
    if stopped != "finished":
        return f"second_agent_failed: it stopped without a commit ({stopped})"
    return f"second_agent_failed: it committed nothing{': ' + note if note else ''}"


def second_computation(ctx: RunContext, ws: Workspace, node_id: str) -> None:
    """Have the second agent rewrite and commit the analysis whose first code ``node_id`` holds a
    sealed confirm result. A first code with no held result needs no comparison, and one whose
    second computation ended before is not run again. Nothing here fails the run: a second agent
    that fails leaves the cause in the record."""
    commit = next(c for c in search.state(ws)["commits"] if c["node_id"] == node_id)
    if commit["confirm"]["status"] != "held" or _second(ws, node_id).get("ended"):
        return
    node = search.node_of(ws, node_id)
    if node.get("kind") == search.CHOSEN:
        # an own-code finding the researcher chose is an analysis of its own: the locked
        # specification of the hypothesis describes the main program, not this code, so a rewrite
        # from it would compare another analysis. Its result stays computed once.
        _keep(
            ws,
            node_id,
            ended=True,
            cause=(
                f"no specification of {node_id} but its own code: the locked specification is "
                "the main program's, so the analysis is computed once"
            ),
        )
        return
    program = hypothesis_of(plan_of(ws), node["hypothesis_id"])["program"]
    settings = limits_of(ws)
    if ctx.budget.remaining < settings.second_agent_min_tokens:
        _keep(
            ws,
            node_id,
            ended=True,
            cause="second_agent_failed: too little of the stage budget was left to run it",
        )
        return
    task = "Rewrite this analysis from its specification alone.\n\n" + json.dumps(
        specification_of(ws, node["hypothesis_id"]), default=str
    )
    note = ""
    try:
        result = run_agent_blocking(
            ctx,
            AGENT,
            key=f"{AGENT}-{node_id}",
            role="stage",
            system=SYSTEM_PROMPT,
            task=task,
            frame_results=True,
            tools=_tools(ws, node_id, program),
            finish=Finish(Ended, _problems(ws, node_id)),
            limits=AgentLimits(
                max_turns=settings.second_agent_max_turns,
                max_tokens=max(1, min(settings.second_agent_max_tokens, ctx.budget.remaining)),
            ),
        )
        stopped = result.stopped
        note = result.output.note if result.output is not None else ""
    except _SUSPENDING:
        raise
    except _BUDGET:
        stopped = "budget"
    except Exception as error:  # noqa: BLE001  # a second agent that broke never fails the run
        stopped = f"error {type(error).__name__}"
    _keep(ws, node_id, ended=True, note=note, cause=_cause(ws, node_id, stopped, note))
