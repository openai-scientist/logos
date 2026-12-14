"""The assistant's tools in an Execution Workspace.

Execution carries out a plan locked before any result, so the assistant has no say on what a
result means: code applies the locked rule. It reads the family, its runs and its reading, and
explains them in plain words (why a result is a lead and not a confirmation, what Holm did to a
p-value, what a low power and a large exaggeration say); it starts the runs on the development
rows, which only carry out the plan; it proposes a deviation from a locked plan, which waits for
the researcher's approval and is recorded with what, why and when. It never opens the sealed
rows, reads the family, writes a conclusion or assembles the package: those are the
researcher's, each a step that cannot be taken back."""

from __future__ import annotations

import json
from typing import Any

from logos_agent import Refused, Result, ToolSpec, tool
from logos_execution.forks import variants
from logos_execution.plan import run_plan

from management.core.errors import APIError
from management.workspace.execution import service
from management.workspace.execution.service import DRAFTED, REQUEST
from management.workspace.models import Workspace
from management.workspace.record import append_record, study_reads, study_writes


def _result(data: Any) -> Result:
    """Names, states, numbers and texts of the family, never a row of data: the whole text is an
    allowed word."""
    text = json.dumps(data, ensure_ascii=False, default=str)
    return Result({"execution": text}, words=["execution", text])


def _reads(protocol) -> dict[str, Any]:
    """What an analysis of this design finds in the sandbox, by name: the columns of
    table.parquet and the plan's values its code needs."""
    plan = run_plan(protocol, "development")
    keys = ("kind", "outcome", "positive_class", "features", "configs", "seed_base")
    return {k: plan.get(k) for k in keys}


def _forks_left(state: service.State) -> list[dict[str, str]]:
    """The locked forks that are the assistant's and have no result yet."""
    done = {(a["design"], a.get("fork")) for a in state.analyses if a.get("result")}
    protocols = state.family.protocols if state.family else {}
    return [
        {"design": d, "fork": v.id, "change": v.change}
        for d, p in protocols.items()
        for v in variants(p)
        if v.kind == "agent" and (d, v.id) not in done
    ]


def _next(state: service.State) -> str:
    f = state.family
    if f is None:
        return "Accept an approved link from Experimental Design."
    done = {k for k, v in state.done.items() if "result" in v}
    developed = [d for d in f.protocols if (d, "development") in done]
    if state.running:
        return "Runs are running: wait for them."
    if state.interrupted:
        return "A run was interrupted by a restart: start it again."
    if len(developed) < len(f.protocols):
        return "Run every design on the development rows."
    if f.confirms and state.seal is None:
        if state.seal_warnings():
            return (
                "Tell the researcher what seal_warnings says before they open the sealed rows: "
                "they open once."
            )
        return "The researcher may open the sealed rows once, with the reason."
    if any((d, "sealed") not in done for d in f.confirms):
        return "The confirmations run on the sealed rows."
    if state.reading is None:
        return "The researcher reads the family together."
    if len(state.conclusions) < len({m["member"] for m in f.members}):
        return "The researcher writes a conclusion for each hypothesis, in their own words."
    if state.package is None:
        return "The researcher assembles the research package."
    return "The package is assembled."


def execution_toolkit(context) -> list[ToolSpec]:
    async def _state() -> tuple[Workspace, service.State]:
        async with study_reads(context.app_state, context.workspace_id) as db:
            workspace = await db.get(Workspace, context.workspace_id)
            return workspace, await service.state_of(db, workspace)

    @tool(reads_outcome=False, changes_data=False, decision=False, title="Đọc tiến độ thực thi")
    async def execution_status() -> Result:
        """The family handed on (its hypotheses, levels and rules), each run with its state, its
        code check and any failure, the seal, the deviations, whether the family was read, the
        conclusions written, the package, and the next step."""
        _, state = await _state()
        f = state.family
        if f is None:
            return _result({"family": None, "next": _next(state)})
        runs = []
        for (design, part), body in sorted(state.done.items()):
            checked = body.get("check") or {}
            runs.append({
                "design": design, "member": f.member(design)["member"], "part": part,
                "state": "done", "failure": body.get("failure"),
                "check": checked.get("status"),
                "problems": [p.get("message") for p in checked.get("problems", [])],
                "not_computed": (body.get("result") or {}).get("not_computed", []),
            })  # fmt: skip
        runs += [{"design": d, "part": p, "state": "running"} for d, p in state.running]
        runs += [{"design": d, "part": p, "state": "interrupted"} for d, p in state.interrupted]
        return _result({
            "family": {
                "key": f.key, "combine": f.combine,
                "members": [{
                    "design": m["design_id"], "member": m["member"], "title": m["title"],
                    "level": m["level"], "primary": m.get("primary", True),
                    "rule": f.protocols[m["design_id"]].analysis.rule.said(),
                    "parts": f.parts(m["design_id"]),
                    "reads": _reads(f.protocols[m["design_id"]]),
                    "forks": [{
                        "id": v.id, "change": v.change, "by": "assistant" if v.kind == "agent"
                        else "code", "why": v.why,
                        "analysed": any(a.get("fork") == v.id and a.get("result")
                                        for a in state.analyses),
                    } for v in variants(f.protocols[m["design_id"]])],
                } for m in f.members],
            },
            "runs": runs,
            "seal": None if state.seal is None else {
                "opened": True, "reason": state.seal.get("reason"),
                "opened_before": state.seal.get("opened_before"),
            },
            "seal_warnings": state.seal_warnings(),
            "deviations": [d.model_dump(mode="json") for d in state.deviations],
            "analyses": [{k: a.get(k) for k in ("seq", "design", "part", "fork", "purpose",
                          "failure", "reproduced")} for a in state.analyses],
            "read": state.reading is not None,
            "conclusions": sorted(state.conclusions),
            "package": None if state.package is None else {"stale": state.package.get("stale")},
            "next": _next(state),
        })  # fmt: skip

    @tool(
        reads_outcome=False, changes_data=False, decision=False,
        title="Đọc kết quả {key}",
    )  # fmt: skip
    async def execution_reading(key: str = "") -> Result:
        """The family's reading once it is read: for each result (or the one ``key`` names), its
        level and why, the rule it was read by, the estimate and its 95% interval, each test's
        p-value before and after the family's adjustment, the conclusion, and the sensitivity at
        the margin. Before the reading: the frozen results of the runs, not yet concluded."""
        _, state = await _state()
        f = state.family
        if f is None:
            raise Refused("no family yet: accept a link from Experimental Design")
        if state.reading is None:
            frozen = {
                f"{d}/{p}": [
                    {"key": i["key"], "label": i["label"], "estimate": i["evidence"]["estimate"],
                     "method": i["evidence"]["method"]}
                    for i in body["result"]["items"]
                ]
                for (d, p), body in state.done.items() if "result" in body
            }  # fmt: skip
            return _result({"read": False, "frozen": frozen,
                            "note": "Not read yet: the family is read together, by the "
                            "researcher, once every result is in."})  # fmt: skip
        readings = state.reading["readings"]
        if key:
            readings = [r for r in readings if r["key"] == key or r["key"].endswith(key)]
            if not readings:
                raise Refused(f"no result {key}: call it without a key to list them")
        rules = {d: p.analysis.rule.said() for d, p in f.protocols.items()}
        return _result({
            "read": True,
            "readings": [{**r, "rule": rules.get(r["design"])} for r in readings],
            "not_computed": state.reading.get("not_computed", []),
        })  # fmt: skip

    @tool(
        reads_outcome=False, changes_data=False, decision=False,
        title="Chạy các thiết kế trên phần phát triển",
    )  # fmt: skip
    async def execution_run() -> Result:
        """Start every design on the development rows, in parallel, as the family locked it. A
        result already frozen is never run again. The sealed rows are not run here."""
        workspace, _ = await _state()
        try:
            started = await service.start_runs(
                context.app_state, workspace, "development", None, user_id=context.user_id
            )
        except APIError as error:
            raise Refused(error.message) from error
        return _result({"started": started,
                        "note": "Runs take minutes; read execution_status later."})  # fmt: skip

    def _deviation_refused(arguments: dict[str, Any]) -> str | None:
        if len(str(arguments.get("reason") or "").strip()) < 20:
            return "give the reason in at least 20 characters: it is printed in the package"
        return None

    async def _deviation_impact(design: str, what: str, reason: str, changes_test: bool) -> Result:
        """What the deviation touches, shown with its approval: the runs of the design, whether
        a result was already seen, and what that does to the design's level."""
        _, state = await _state()
        f = state.family
        if f is None or design not in f.protocols:
            return _result({"design": design, "known": False})
        seen = any(d == design and "result" in v for (d, _p), v in state.done.items())
        runs = sorted(f"{d}/{p}" for (d, p) in state.done if d == design)
        if changes_test and seen:
            effect = "lowers this design to exploration: a test changed after a result was seen"
        elif changes_test:
            effect = "the test changes before any result: the design keeps its level"
        else:
            effect = "reported only: no test changes, no level changes"
        return _result({"design": design, "runs": runs, "after_results": seen, "effect": effect,
                        "read_already": state.reading is not None})  # fmt: skip

    @tool(
        reads_outcome=False, changes_data=False, decision=True,
        title="Đề xuất lệch khỏi kế hoạch của {design}: {what}",
        refuses=_deviation_refused, preview=_deviation_impact,
    )  # fmt: skip
    async def execution_propose_deviation(
        design: str, what: str, reason: str, changes_test: bool
    ) -> Result:
        """Record a change from a design's locked plan once the researcher approves it: what
        changes, the reason (printed in the package), and whether it changes a test. Whether a
        result had been seen is read from the record; a change of a test after a result lowers
        that design to a lead."""
        workspace, _ = await _state()
        try:
            found = await service.add_deviation(
                context.app_state, workspace, design, what, reason, changes_test,
                user_id=context.user_id,
            )  # fmt: skip
        except APIError as error:
            raise Refused(error.message) from error
        return _result({"recorded": found.model_dump(mode="json")})

    @tool(
        reads_outcome=True, changes_data=False, decision=False,
        title="Phân tích {design} trên phần {part}: {purpose}",
    )  # fmt: skip
    async def execution_analyse(
        design: str, part: str, purpose: str, code: str, fork: str = ""
    ) -> Result:
        """Run your own Python analysis beside the locked one, in the sandbox (network off): a
        fork of the plan that code does not run (name it in ``fork``), an error analysis, a
        calibration, a subgroup. ``part``: development, or sealed once the researcher opened
        it for a design that confirms there. The code starts as in a
        notebook, with these ready: ``np``, ``pd``,
        ``table`` (the rows, the development rows first), ``plan`` (the locked plan:
        ``plan["features"]``, ``plan["outcome"]``), ``y`` (the outcome, 1 for the positive
        class), ``predictions(config_id)`` (on the sealed part: the locked model fitted on the
        development rows, a frame with ``y`` and ``p`` for each sealed row, indexed as
        ``table``) and ``save(items, notes)``. End with save: each item is {"label", "estimate",
        "low", "high", "n"}, n the rows behind it; low and high only
        when you computed an interval. For example, how well the predicted risk
        matches what happened:

            d = predictions("C2")
            for k, g in d.groupby(pd.qcut(d.p, 5, labels=False, duplicates="drop")): ...
            save(items, "observed minus predicted, by fifth")

        A fork that repeats the analysis without some columns: on the sealed part, score
        ``predictions(config_id, without=["a", "b"])`` of both arms with the plan's metric
        (scikit-learn is there), and save their difference with a bootstrap interval.

        execution_status gives each design's columns and config ids (``reads``). What the code
        prints comes back as ``output``: look first when you need to. An analysis that gave no
        result is not done: correct the code and run it again. Only aggregates over enough rows
        leave. It runs twice in fresh sandboxes; the record says whether the numbers were the
        same. Its result is exploration: it never changes a conclusion."""
        from management.workspace.execution.analyse import analyse

        workspace, _ = await _state()
        try:
            done = await analyse(
                context.app_state, workspace, design=design, part=part, purpose=purpose,
                code=code, fork=fork or None, user_id=context.user_id,
                actor_label=f"{context.role}:{context.model}",
            )  # fmt: skip
        except APIError as error:
            raise Refused(error.message) from error
        if done["result"] is None:
            done["next"] = "No result yet: correct the code, end it with save(...), run it again."
        done["forks_left"] = _forks_left((await _state())[1])
        keys = (
            "next",
            "forks_left",
            "seq",
            "result",
            "failure",
            "reproduced",
            "level",
            "output",
            "columns",
            "plan_keys",
        )
        return _result({k: done[k] for k in keys if k in done})

    @tool(
        reads_outcome=False, changes_data=False, decision=False,
        title="Soạn nháp kết luận cho {member}",
    )  # fmt: skip
    async def execution_draft_conclusion(member: str, text: str, readings: list[str]) -> Result:
        """Draft the conclusion of one hypothesis for the researcher, once the family is read:
        what the locked rule concluded, at what level, with the interval, the forks and the
        limits that bear on it, in plain words. ``readings``: the key of every result the text
        speaks of; each result of the hypothesis on its last part must be there. It waits for
        the researcher, who rewrites it in their own words or not; it is never their
        conclusion."""
        workspace, state = await _state()
        if state.reading is None:
            raise Refused("the family is not read yet: a conclusion follows the reading")
        if member not in {m["member"] for m in state.family.members}:
            raise Refused(f"no hypothesis {member} in the family")
        if len(text.strip()) < 40:
            raise Refused("a draft says the conclusion, its level and its interval: 40 characters")
        left = sorted(
            r["key"]
            for r in state.reading["readings"]
            if r["member"] == member
            and r["part"] == state.family.parts(r["design"])[-1]
            and r["key"] not in readings
        )
        if left:
            raise Refused(f"the draft leaves out results of {member}: {', '.join(left)}")
        async with study_writes(context.app_state, context.workspace_id) as db:
            await append_record(
                db, context.workspace_id, kind=DRAFTED,
                payload={"family": state.family.ref, "member": member, "text": text.strip()[:4000],
                         "summary": f"A draft conclusion for {member}, for the researcher."},
                actor_kind="agent", actor_user_id=context.user_id,
                actor_label=f"{context.role}:{context.model}",
            )  # fmt: skip
        return _result({"drafted": member, "waits_for": "the researcher",
                        "forks_left": _forks_left(state)})  # fmt: skip

    @tool(
        reads_outcome=False, changes_data=False, decision=False,
        title="Gửi yêu cầu sang {to}: {what}",
    )  # fmt: skip
    async def execution_request(to: str, what: str, reason: str) -> Result:
        """Ask an earlier Workspace for something Execution cannot do itself: ``design`` (a run
        that cannot converge, a check the plan should have had) or ``data`` (a value that looks
        wrong, a unit column a split needs). It is recorded and listed in the package; the
        Workspace asked handles it in its own Workspace, and a change there is a new family."""
        if to not in ("design", "data"):
            raise Refused("to is design or data")
        if len(reason.strip()) < 20:
            raise Refused("say why in at least 20 characters")
        _, state = await _state()
        if state.family is None:
            raise Refused("no family yet")
        async with study_writes(context.app_state, context.workspace_id) as db:
            row = await append_record(
                db, context.workspace_id, kind=REQUEST,
                payload={"family": state.family.ref, "to": to, "what": what.strip()[:600],
                         "why": reason.strip()[:2000],
                         "summary": f"A request to the {to} Workspace: {what[:80]}"},
                actor_kind="agent", actor_user_id=context.user_id,
                actor_label=f"{context.role}:{context.model}",
            )  # fmt: skip
        return _result({"requested": to, "seq": row.seq})

    return [
        execution_draft_conclusion,
        execution_request,
        execution_status,
        execution_reading,
        execution_run,
        execution_propose_deviation,
        execution_analyse,
    ]
