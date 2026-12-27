"""The assistant's tools in an Execution Workspace.

Execution carries out a plan locked before any result, so the assistant has no say on what a
result means: code applies the locked rule. It reads the family, its runs and its reading, and
explains them in plain words; it analyses beside the plan, sets the results beside the papers the
question rests on and drafts a conclusion; it proposes a deviation from a locked plan, which
waits for the researcher's approval. The platform starts the runs, reads the family and keeps
every account of what was done (``initiative``), so no tool here reports, ticks off or files
anything. It never opens the sealed rows, writes a conclusion or assembles the package: those
are the researcher's, each a step that cannot be taken back."""

from __future__ import annotations

import json
from typing import Any, Literal

from logos_agent import Refused, Result, ToolSpec, tool
from logos_execution.contents import papers_of
from logos_execution.forks import variants
from logos_execution.plan import run_plan
from pydantic import BaseModel

from management.core.errors import APIError
from management.workspace.execution import service
from management.workspace.execution.analyse import analyse, sealed_looks_left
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
    """Whose step is next, and which."""
    f = state.family
    if f is None:
        return "The researcher accepts an approved link from Experimental Design."
    if state.running:
        return "The platform's runs are running; you are asked again when they end."
    failed = [f"{d} ({p})" for (d, p), b in state.done.items() if "failure" in b]
    if failed and state.reading is None:
        return f"Find why {', '.join(failed)} gave no result, then run again or say what to change."
    if f.confirms and state.seal is None:
        return (
            "The researcher may open the sealed rows, once, with the reason"
            + (": tell them first what seal_warnings says." if state.seal_warnings() else ".")
        )  # fmt: skip
    if state.reading is None:
        return "The platform reads the family once every result is in."
    if len(state.conclusions) < len({m["member"] for m in f.members}):
        return "The researcher writes a conclusion for each hypothesis, in their own words."
    if state.package is None:
        return "The researcher assembles the research package."
    return "The package is assembled."


def _overview(found: dict[str, Any]) -> dict[str, Any]:
    """The study in one look: what each part of the contents holds, the long ones by name."""
    q = found["question"]
    return {
        "question": q.get("question") or q,
        "hypotheses": [
            {k: h[k] for k in ("label", "statement", "refuted_if", "mechanism", "rival")}
            for h in q.get("hypotheses") or []
        ],
        "papers": [
            {k: p[k] for k in ("label", "title", "kept", "stance", "quote_checked")}
            for p in q.get("papers") or []
        ],
        "gaps": [{k: g[k] for k in ("label", "text")} for g in q.get("gaps") or []],
        "limitations": found["limitations"],
        "not_delivered": [
            {k: p.get(k) for k in ("kind", "design", "id", "name", "why")}
            for p in found["promises"] if p["state"] == "not_delivered"
        ],
        "parts": sorted(k for k, v in found.items() if isinstance(v, (dict, list)) and v),
    }  # fmt: skip


def _named(value: Any, name: str) -> list[Any]:
    """Every object inside ``value`` that ``name`` names (its label, id, key or name)."""
    if isinstance(value, dict):
        if name in (value.get("label"), value.get("id"), value.get("key"), value.get("name")):
            return [value]
        value = list(value.values())
    return [x for v in value for x in _named(v, name)] if isinstance(value, list) else []


class AgainstPaper(BaseModel):
    """How one result stands beside one paper of the question."""

    #: its label in the study: "paper 3"
    paper: str
    relation: Literal["agrees", "differs", "extends", "not_comparable"]
    #: what the paper reports, what this study found, and what in population, outcome, method or
    #: measure could make them alike or different
    why: str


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
            "sealed_looks_left": {d: sealed_looks_left(state, d) for d in f.confirms},
            "open_points": state.open_points(),
            "conclusions": sorted(state.conclusions),
            "package": None if state.package is None else {"stale": state.package.get("stale")},
            "next": _next(state),
        })  # fmt: skip

    @tool(
        reads_outcome=False, changes_data=False, decision=False,
        title="Đọc nghiên cứu {part} {name}",
    )  # fmt: skip
    async def execution_study(part: str = "", name: str = "") -> Result:
        """What the four Workspaces hold on this study, as the research package will. Empty: the
        question, its hypotheses, the papers and gaps it rests on, every limitation, and what
        the plan promised and is not there yet. ``part``: one part in full (question, data,
        designs, results, figures, tables, promises, explorations, literature, limitations).
        ``name``: only what it names in the study or in ``part``: a paper ("paper 2", with the
        passage quoted from it), a gap, a figure, a design."""
        async with study_reads(context.app_state, context.workspace_id) as db:
            workspace = await db.get(Workspace, context.workspace_id)
            state = await service.state_of(db, workspace)
            if state.family is None:
                raise Refused("no family yet: the researcher accepts a link from the design")
            found = await service.contents_of(db, workspace, state, "Research package (draft)")
        if part and part not in found:
            raise Refused(f"no part {part}: {', '.join(_overview(found)['parts'])}")
        shown = found[part] if part else found
        if name:
            shown = _named(shown, name.strip())
            if not shown:
                raise Refused(f"nothing named {name}: call it without a name to see the labels")
        elif not part:
            shown = _overview(found)
        return _result(shown)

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
        """Run again the designs whose development run failed or was cut short (the platform
        started every one by itself). A result already frozen is never run again."""
        workspace, _ = await _state()
        try:
            started = await service.start_runs(
                context.app_state, workspace, "development", None, user_id=context.user_id
            )
        except APIError as error:
            raise Refused(error.message) from error
        return _result({"started": started,
                        "note": "You are asked again when they end: do not wait."})  # fmt: skip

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
        design: str, part: str, purpose: str, code: str, fork: str = "", answers: str = ""
    ) -> Result:
        """Run your own Python analysis beside the locked one, in the sandbox (network off): a
        fork of the plan that code does not run (name it in ``fork``), a check of a review's
        point (its id in ``answers``), or whatever would change how the result is understood.
        Anything fitted or chosen for a sealed look (a recalibration, a threshold) is fitted in
        a development analysis first: save its numbers there, then write them as constants in
        the sealed analysis's code, so no sealed outcome chooses them.
        ``purpose``: what the analysis finds out, in words a reader of the paper reads; it never
        names a review's point (that is what ``answers`` is for). An item's ``label`` says what
        its estimate is and in what it is counted (a number of rows, a share, a difference in
        the metric).
        ``part``: development, as often as you like; or sealed, once the family is read and
        only for a design that confirms there: the forks, and a few looks beside them
        (``sealed_looks_left``). The code starts as in a
        notebook, with these ready: ``np``, ``pd``,
        ``table`` (the rows, the development rows first), ``plan`` (the locked plan:
        ``plan["features"]``, ``plan["outcome"]``), ``y`` (the outcome, 1 for the positive
        class), ``folds(config_id)`` (the run's own predictions of the part, as the platform made
        them: on the development rows each row's out-of-fold prediction, with ``repeat``,
        ``fold``, ``y`` and ``p``, indexed as ``table``; every configuration has the same
        rows in the same order, so compare two by position, never by a merge; in a sealed
        analysis it gives the sealed rows' predictions, never the development ones),
        ``predictions(config_id)`` (on the sealed part: the locked model fitted on the
        development rows, a frame with ``y`` and ``p`` for each sealed row, indexed as
        ``table``; ``without=[...]`` refits it without some columns),
        ``units`` (the unit each row belongs to: split and resample by it) and
        ``interval(statistic, rows)`` (low, high: a bootstrap of whole units). End with
        ``save(items, notes, tables)``: each item is {"label", "estimate", "low", "high", "n"},
        n the rows behind it, low and high only when you computed an interval;
        each table is {"title", "rows", "x", "y"}, its rows a DataFrame or dicts, each
        with a column named exactly ``n``, the rows of data behind it, and with
        ``x`` and ``y`` (two of its columns) it is a curve the researcher sees drawn.
        For example, where the errors are:

            d = folds("C2")
            d["miss"] = (d.y - d.p).abs(); d["group"] = table.loc[d.index, "region"]
            t = d.groupby("group").agg(miss=("miss", "mean"), n=("miss", "size")).reset_index()
            low, high = interval(lambda r: r.miss.mean(), d)
            save([{"label": "mean miss", "estimate": d.miss.mean(), "low": low, "high": high,
                   "n": len(d)}], tables=[{"title": "Miss by group", "rows": t}])

        A fork that repeats the analysis without some columns: on the sealed part, score
        ``predictions(config_id, without=["a", "b"])`` of both arms with the plan's metric
        (scikit-learn is there), and save their difference with a bootstrap interval.

        execution_status gives each design's columns and config ids (``reads``). What the code
        prints comes back as ``output``: look first when you need to. An analysis that gave no
        result is not done: correct the code and run it again. Only aggregates over enough rows
        leave. It runs twice in fresh sandboxes; the record says whether the numbers were the
        same. Its result is exploration: it never changes a conclusion."""
        workspace, _ = await _state()
        try:
            done = await analyse(
                context.app_state, workspace, design=design, part=part, purpose=purpose,
                code=code, fork=fork or None, answers=answers or None, user_id=context.user_id,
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
    async def execution_draft_conclusion(
        member: str,
        text: str,
        papers: list[AgainstPaper] | None = None,
        answers: list[str] | None = None,
    ) -> Result:
        """Draft the conclusion of one hypothesis for the researcher, once the family is read:
        what was found and how sure it is, what could explain it or break it, what it adds to
        what was known, and what would settle the rest, in plain words. Every result of the
        hypothesis is shown beside it by the platform: do not list them. ``papers``: how the
        result stands beside papers the question kept; only one whose quoted passage was
        checked can agree or differ. ``answers``: the ids of the review's points this draft
        takes up. A new draft replaces the one before. It waits for the researcher, who
        rewrites it in their own words or not; it is never their conclusion."""
        workspace, state = await _state()
        if state.reading is None:
            raise Refused("the family is not read yet: a conclusion follows the reading")
        if member not in {m["member"] for m in state.family.members}:
            raise Refused(f"no hypothesis {member} in the family")
        if not text.strip():
            raise Refused("the draft is empty")
        if unknown := sorted(set(answers or []) - set(state.points())):
            raise Refused(f"no point {', '.join(unknown)} in a review of this work")
        if papers:
            async with study_reads(context.app_state, context.workspace_id) as db:
                study = papers_of(await service.sources(db, workspace, state))
            kept = {k: p for k, p in study.items() if p["kept"]}
            for x in papers:
                if x.paper not in kept:
                    raise Refused(f"{x.paper} is not a paper the question kept: {sorted(kept)}")
                if x.relation in ("agrees", "differs") and not kept[x.paper]["quote_checked"]:
                    raise Refused(f"no passage of {x.paper} was checked: it cannot {x.relation}")
        async with study_writes(context.app_state, context.workspace_id) as db:
            await append_record(
                db, context.workspace_id, kind=DRAFTED,
                payload={"family": state.family.ref, "member": member, "text": text.strip()[:4000],
                         "papers": [x.model_dump() for x in papers or []],
                         "answers": list(dict.fromkeys(answers or [])),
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
        if not reason.strip():
            raise Refused("say why")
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
        execution_study,
        execution_draft_conclusion,
        execution_request,
        execution_status,
        execution_reading,
        execution_run,
        execution_propose_deviation,
        execution_analyse,
    ]
