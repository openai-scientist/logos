"""The assistant's tools in an Execution Workspace.

Execution carries out a plan locked before any result, so the assistant has no say on what a
result means: code applies the locked rule. It reads the family, its runs and its reading, and
explains them in plain words; it analyses beside the plan, sets the results beside the papers the
question rests on and drafts a conclusion; it proposes a deviation from a locked plan, which
waits for the researcher's approval. The platform starts the runs, reads the family and keeps
every account of what was done (``initiative``), so no tool here reports, ticks off or files
anything. It opens the sealed rows only as approved with the plan, and never
writes a conclusion or assembles the package: those are the researcher's, each a step that cannot
be taken back."""

from __future__ import annotations

import json
from typing import Any, Literal
from uuid import UUID

from logos_agent import Refused, Result, ToolSpec, tool
from logos_data.objects import NO_REASON
from logos_design.parts import drawn
from logos_execution.contents import papers_of
from logos_execution.forks import variants
from logos_execution.page import answer_told
from logos_execution.plan import run_plan
from logos_execution.words import verdict
from pydantic import BaseModel

from management.core.errors import APIError
from management.workspace import objects, report, requests
from management.workspace import review as reviews
from management.workspace.continuity import deliver
from management.workspace.execution import results, service
from management.workspace.execution.analyse import analyse, sealed_looks
from management.workspace.execution.service import DRAFTED, REQUEST
from management.workspace.models import Workspace
from management.workspace.record import Actor, append_record, study_reads, study_writes
from management.workspace.show import latest_words, persons_words


def _result(data: Any) -> Result:
    """Names, states, numbers and texts of the family, never a row of data: the whole text is an
    allowed word."""
    text = json.dumps(data, ensure_ascii=False, default=str)
    return Result({"execution": text}, words=["execution", text])


def _reads(protocol) -> dict[str, Any]:
    """What an analysis of this design finds in the sandbox, by name: the columns of
    table.parquet and the plan's values its code needs."""
    plan, leaking = run_plan(protocol, "development"), protocol.data.leaking()
    keys = ("kind", "outcome", "positive_class", "features", "configs", "seed_base", "groups",
            "adjust_for")  # fmt: skip
    return {
        # an empty one says nothing of this plan: a comparison of groups has no features
        **{k: plan[k] for k in keys if plan.get(k) not in (None, [], {})},
        "columns": [c.name for c in protocol.data.columns if c.name not in leaking],
    }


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


NO_FAMILY = "no family yet: the researcher accepts a link from Experimental Design first"


def _next(state: service.State) -> str:
    """Whose step is next, and which."""
    f = state.family
    if f is None:
        return "The researcher accepts an approved link from Experimental Design."
    if state.running:
        return "The platform's runs are running; you are asked again when they end."
    failed = [f"{d} ({p})" for (d, p), b in state.done.items() if "failure" in b]
    if failed and state.reading is None:
        return (f"Find why {', '.join(failed)} gave no result, then run again or say what to "
            "change. "
            "If nothing helps, the study still ends: " + (
                "the researcher can write an initial conclusion now, on what did run and why the "
                "rest gave no number." if f.confirms and state.seal is None else
                "after your turn the platform reads what did run, and says why the rest gave no "
                "number."
            ))  # fmt: skip
    if f.confirms and state.seal is None:
        return state.goes_on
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
        # a study that began in Design has its question in the locked plans, not a missing one
        **({"question_of_the_plans": [
            {k: d.get(k) for k in ("title", "question", "rule")} for d in found["designs"]
        ]} if q.get("why") == "typed_in" else {}),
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
    #: its label in the study: "paper 3"
    paper: str
    relation: Literal["agrees", "differs", "extends", "not_comparable"]
    #: what the paper reports, what this study found, and what in population, outcome, method or
    #: measure could make them alike or different
    why: str


def execution_toolkit(context) -> list[ToolSpec]:
    def _actor() -> Actor:
        return Actor("agent", context.user_id, f"{context.role}:{context.model}")

    async def _seen(state: service.State) -> None:
        await service.results_seen(context.app_state, context.workspace_id, state,
                                   "execution_read", _actor())  # fmt: skip

    async def _state() -> tuple[Workspace, service.State]:
        async with study_reads(context.app_state, context.workspace_id) as db:
            workspace = await db.get(Workspace, context.workspace_id)
            return workspace, await service.state_of(db, workspace)

    async def status() -> Result:
        """The family, its runs and whose step is next."""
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
        warnings = state.seal_warnings()
        if any(w["from_scores"] for w in warnings):
            await _seen(state)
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
                        # one code runs was read as not planned: the study went back to Design
                        **({"analysed": any(a.get("fork") == v.id and a.get("result")
                                            for a in state.analyses)} if v.kind == "agent" else
                           {"runs": "not at all: it is the main analysis itself, or there is "
                                    "nothing to treat (why)"} if v.kind in ("same", "none") else
                           {"runs": f"by itself with the {f.parts(m['design_id'])[-1]} rows; its "
                                    "result then stands beside the main one, nothing to ask for"}),
                    } for v in variants(f.protocols[m["design_id"]])],
                } for m in f.members],
            },
            "runs": runs,
            "seal": None if state.seal is None else {
                "opened": True, "reason": state.seal.get("reason"),
                "opened_before": state.seal.get("opened_before"),
            },
            "sealed_rows_already_opened": state.rows_opened,
            "seal_warnings": warnings,
            "deviations": [d.model_dump(mode="json") for d in state.deviations],
            "analyses": [{k: a.get(k) for k in ("seq", "design", "part", "fork", "purpose",
                          "failure", "reproduced")} for a in state.analyses],
            "read": state.reading is not None,
            "sealed_looks_beside_the_plan": {d: sealed_looks(state, d) for d in f.confirms},
            "review": [p.row() for p in state.points.values()],
            "requests": state.requests,
            "conclusions": sorted(state.conclusions),
            "initial_conclusions": sorted(state.initial),
            "package": None if state.package is None else {"stale": state.package.get("stale")},
            "their_latest_words": await latest_words(context.app_state, context.workspace_id),
            "next": _next(state),
        })  # fmt: skip

    async def study(part: str, name: str) -> Result:
        """What the four Workspaces hold, as the research package will."""
        async with study_reads(context.app_state, context.workspace_id) as db:
            workspace = await db.get(Workspace, context.workspace_id)
            state = await service.state_of(db, workspace)
            if state.family is None:
                raise Refused(NO_FAMILY)
            found = await service.contents_of(db, workspace, state, "Research package (draft)")
        if not part and name in found:  # a part asked for by its name
            part, name = name, ""
        if part and part not in found:
            held = ", ".join(_overview(found)["parts"])
            raise Refused(f"no part {part}: study, reading, overview, {held}")
        shown = found[part] if part else found
        if name:
            shown = _named(shown, name.strip())
            if not shown:
                raise Refused(f"nothing named {name}: read it without a name to see the labels")
        elif not part:
            shown = _overview(found)
        if part == "designs" and not name and isinstance(shown, list):
            # both stand in the default view's limitations; a design named gives them whole
            shown = [
                {**d, "plan_review": f"{len(d.get('plan_review') or [])} points: name this design",
                 "limits": f"{len(d.get('limits') or [])}: in limitations, or name this design"}
                for d in shown
            ]  # fmt: skip
        if part:
            seen = service.shows_results(part, shown)
        else:  # a name looked up over the whole study: what it found in each part
            seen = bool(name) and any(service.shows_results(p, _named(found.get(p), name.strip()))
                                      for p in service.RESULT_PARTS)  # fmt: skip
        if seen:
            await _seen(state)
        return _result(shown)

    async def reading(key: str) -> Result:
        """The family's reading, or the frozen results before it."""
        workspace, state = await _state()
        f = state.family
        if f is None:
            raise Refused(NO_FAMILY)
        if state.reading is None:
            frozen = {
                f"{d}/{p}": [
                    {"key": i["key"], "label": i["label"], "estimate": i["evidence"]["estimate"],
                     "standard_error": i["evidence"].get("se"),
                     "method": i.get("method") or i["evidence"]["method"]}
                    for i in body["result"]["items"]
                ]
                for (d, p), body in state.done.items() if "result" in body
            }  # fmt: skip
            if any(frozen.values()):
                await _seen(state)
            first = service.lead(state)
            return _result({"read": False, "frozen": frozen,
                            # by the locked rules on the development rows: exploration
                            **({"development_lead": first} if first else {}),
                            "note": "Not read yet: the family is read together once every result "
                            "is in." + (" development_lead is what the development rows say by "
                            "the same rules: exploration, to be told as such." if first else "")
                            })  # fmt: skip
        readings = state.reading["readings"]
        if key:
            readings = [r for r in readings if r["key"] == key or r["key"].endswith(key)]
            if not readings:
                held = ", ".join(r["key"] for r in state.reading["readings"])
                raise Refused(f"no result {key}: one of {held}")
        rules = {d: p.analysis.rule.said() for d, p in f.protocols.items()}
        draws = {d: drawn(next((r.asked for r in p.received if r.kind == "claim"), ""))
                 for d, p in f.protocols.items()
                 if p.estimand and p.estimand.claim == "causal"}  # fmt: skip
        draws |= {x["design"]: x["unrecorded"] for x in state.reading.get("forks") or []
                  if x.get("unrecorded")}  # fmt: skip
        async with study_reads(context.app_state, context.workspace_id) as db:
            found = await service.contents_of(db, workspace, state, "Draft")
        return _result({
            "read": True,
            # in the words the report opens with; "yes" and "no" are of the hypothesis, which may
            # say that nothing changes, and were read as the answer to what the person asked
            "answers": [{**{k: v for k, v in a.items() if k not in ("answer", "asked")},
                         "answer": answer_told(found, a), "hypothesis": verdict(a),
                         **({"cause": draws[a["design"]]} if a["design"] in draws else {})}
                        for a in found["answers"]],
            "readings": [{**r, "rule": rules.get(r["design"])} for r in readings],
            "not_computed": state.reading.get("not_computed", []),
        })  # fmt: skip

    async def overview() -> dict[str, Any] | None:
        from management.workspace.execution.reading import gathered
        from management.workspace.execution.results import from_runs

        workspace, state = await _state()
        made = (await gathered(context.app_state, workspace, _actor()))["overview"]
        if from_runs(made):
            await _seen(state)
        return made

    @tool(
        reads_outcome=True, changes_data=False, decision=False, current=True,
        title="Read the study and its results",
    )  # fmt: skip
    async def execution_read(part: str = "", name: str = "") -> Result:
        """Read where the work stands and what it holds. ``part``:

        - empty: the family handed on (hypotheses, levels, rules, and in ``reads`` the columns
          and config ids of each design), each run with its code check and any failure, the seal,
          the deviations, your analyses and requests, the points of the independent review, the
          next step;
        - ``study``: the question, its hypotheses, the papers and gaps it rests on, every
          limitation, what the plan promised and is not there yet, and the names of the other
          parts, each read in full by its name (data, designs, figures, explorations ...);
        - ``reading``: each result with its level and why, its rule, its interval, its p-values
          before and after the family's adjustment, and in ``answers`` the answer to each
          hypothesis (yes, more_unclear_size, no, inconclusive, not_answerable), in ``otherwise``
          the planned checks that answer otherwise (tell both, with what each changed), why an
          open one is open and the draft of its second round. Before the family is read: the
          frozen results, not yet concluded;
        - ``overview``: what the study adds up to, to write its report from.

        ``name``: only what it names there: a paper ("paper 2", with the passage quoted from it),
        a gap, a figure, a design, a result's key, an analysis of the overview."""
        name = name.strip()
        if part == "overview":
            return report.told(await overview(), name, results.SECTIONS)
        if part == "reading":
            return await reading(name)
        if not part and not name:
            return await status()
        return await study("" if part == "study" else part, name)

    @tool(
        reads_outcome=False, changes_data=False, decision=False,
        title="Run the plans on the rows already open",
    )  # fmt: skip
    async def execution_run() -> Result:
        """Run again the designs whose run failed or was cut short (the platform started every
        one by itself): on the development rows and, once they were opened, on the
        sealed rows. A result already frozen is never run again, and none is added once the family
        was read: the reading is corrected for the results it had."""
        workspace, state = await _state()
        if state.reading is not None:
            raise Refused(
                "the family was read, corrected for the results it had: a result added now would "
                "not be part of it. Carry the missing one as a limitation, or have the plan "
                "locked again as a new family"
            )
        opened = state.seal is not None and state.family is not None and state.family.confirms
        started = []
        try:
            for part in ("development", *(["sealed"] if opened else [])):
                started += await service.start_runs(
                    context.app_state, workspace, part, None, user_id=context.user_id,
                    by_agent=f"{context.role}:{context.model}",
                )  # fmt: skip
        except APIError as error:
            raise Refused(error.message) from error
        if not started:
            return _result({"started": [], "note": "Nothing to run again: every run has its "
                            "result or is still running (execution_read)."})  # fmt: skip
        return _result({"started": started,
                        "note": "You are asked again when they end: do not wait."})  # fmt: skip

    @tool(
        reads_outcome=False, changes_data=False, decision=False, title="Start the final check",
    )  # fmt: skip
    async def execution_final_check() -> Result:
        """Start the final check they approved with the plan: the answer is checked on the rows kept
        aside, once and for all. Call it after the first look, when nothing you found changes what
        the plan means and nobody asked, in whatever words, to stop or to wait
        (``their_latest_words`` in execution_read). The rows open when your turn ends; a card that
        waits, or a word from them before that, drops it. Where that approval does not cover the
        check any more, it is refused and says why: they then start it on their screen."""
        _, state = await _state()
        if state.family is None or not state.family.confirms or state.seal is not None:
            raise Refused("no final check is still to come: execution_read says where it stands")
        if why := state.asks_first:
            raise Refused(f"the researcher starts this check, because {why}. Tell them so, and "
                          "what it would settle: the button is on their screen")  # fmt: skip
        return _result({"final_check": "starts when this turn ends. A word of theirs before that, "
                        "or a turn that is cut off, drops it: call it again then, unless they "
                        "asked to stop or to wait."})  # fmt: skip

    def _deviation_refused(arguments: dict[str, Any]) -> str | None:
        if not str(arguments.get("reason") or "").strip():
            return "give the reason: it is printed in the package"
        return None

    async def _deviation_impact(design: str, what: str, reason: str, changes_test: bool) -> Result:
        """What the deviation touches, shown with its approval: whether a result was already seen,
        what that does to the claim, and what each answer does."""
        _, state = await _state()
        f = state.family
        if f is None or design not in f.protocols:
            held = ", ".join(f.protocols) if f is not None else "none yet"
            raise Refused(f"no design {design} in this family: one of {held}")
        seen = any(d == design and "result" in v for (d, _p), v in state.done.items())
        if changes_test and seen:
            effect = "A result was seen before, so this one counts as a first look, not confirmed."
        elif changes_test:
            effect = "No result was seen yet, so the plan can show as much as before."
        else:
            effect = "No test changes, so its result counts as much as before."
        brief = {
            "if_you_agree": f"The report says what changed and why. {effect}",
            "if_you_do_not": "The plan stays as it was locked, and the work goes on with it.",
            "plan": f.member(design)["title"],
            "change": what,
            "reason": reason,
        }
        return Result({"brief": brief}, words=["brief", *brief, *brief.values()])

    @tool(
        reads_outcome=False, changes_data=False, decision=True,
        title="Depart from the locked plan: {what}",
        refuses=_deviation_refused, preview=_deviation_impact,
    )  # fmt: skip
    async def execution_propose_deviation(
        design: str, what: str, reason: str, changes_test: bool
    ) -> Result:
        """Record a change from a design's locked plan once the researcher approves it. Look into it
        first and propose the one change you would make. ``what``: the change, in their words.
        ``reason`` (printed in the package): why you advise it, what it costs, what you are not
        sure of, and what happens if they leave the plan as it is. ``changes_test``: whether it
        changes a test; after a result was seen, that lowers the design to a lead."""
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
        title="Analyse: {purpose}",
    )  # fmt: skip
    async def execution_analyse(
        design: str,
        part: Literal["development", "sealed"],
        purpose: str,
        code: str,
        fork: str = "",
    ) -> Result:
        """Run your own Python analysis beside the locked one, in the sandbox (network off): a
        fork of the plan that code does not run (name it in ``fork``), a check of a review's
        point, or whatever would change how the result is understood.
        ``part``: development, as often as you like; or sealed, once the family is read and
        only for a design that confirms there. A look beside the forks explores: each is counted
        (``sealed_looks_beside_the_plan``) and told. The code starts as in a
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

        What the code prints comes back as ``output``: look first when you need to. Only aggregates
        over enough rows leave. It runs twice in fresh sandboxes; the record says whether the
        numbers were the same. Its result is exploration: it never changes a conclusion."""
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
            "stopped_by",
            "exit_code",
            "reproduced",
            "level",
            "output",
            "columns",
            "plan_keys",
        )
        return _result({k: done[k] for k in keys if k in done})

    @tool(
        reads_outcome=False, changes_data=False, decision=False,
        title="Draft a conclusion for you",
    )  # fmt: skip
    async def execution_draft_conclusion(
        member: str,
        text: str,
        papers: list[AgainstPaper] | None = None,
    ) -> Result:
        """Draft the conclusion of one hypothesis for the researcher, on the results there are.
        Its first paragraph is two short plain sentences that stand alone, for a reader who sees
        nothing else: what was found, with its number, and how sure that is or what comes next.
        Then, after an empty line, what could explain it or break it, what it adds to
        what was known, and what would settle the rest. Every result of the
        hypothesis is shown beside it by the platform: do not list them. ``papers``: how the
        result stands beside papers the question kept; only one whose quoted passage was
        checked can agree or differ. A draft after the review carries its corrections. A new
        draft replaces the one before. It waits for the researcher, who
        rewrites it in their own words or not; it is never their conclusion."""
        workspace, state = await _state()
        if state.family is None or service.standing(state) is None:
            raise Refused("no result to conclude on yet: a run is still to come (execution_read)")
        if member not in (held := {m["member"] for m in state.family.members}):
            raise Refused(f"no hypothesis {member} in the family: one of {sorted(held)}")
        if not text.strip():
            raise Refused("the draft is empty: give the conclusion in text")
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
                payload={"family": state.family.ref, "member": member, "text": text.strip(),
                         "papers": [x.model_dump() for x in papers or []],
                         "summary": f"A draft conclusion on {state.family.hypothesis(member)}, "
                         "for the researcher."},
                actor_kind="agent", actor_user_id=context.user_id,
                actor_label=f"{context.role}:{context.model}",
            )  # fmt: skip
        said = await persons_words(context.app_state, context.workspace_id)
        return _result({"drafted": member, "waits_for": "the researcher",
                        "numbers_not_in_results": service.numbers_not_shown(state, text, said),
                        "forks_left": _forks_left(state)})  # fmt: skip

    @tool(
        reads_outcome=False, changes_data=False, decision=False,
        title="Ask the {to} step: {what}",
    )  # fmt: skip
    async def execution_request(to: Literal["design", "data"], what: str, reason: str) -> Result:
        """Ask an earlier Workspace for something Execution cannot do itself: ``design`` (a run
        that cannot converge, a check the plan should have had) or ``data`` (a value that looks
        wrong, a unit column a split needs). A cell among the opened rows that a cleaning rule
        approved before should have caught is yours: Data cannot see it. Compute the planned
        comparison again with that rule applied, with its range (execution_analyse), and give it
        beside the locked result, which stays, as a change from the plan. A request is sent to that
        Workspace's assistant at once and listed in the package. Its answer comes back to you in a
        new turn: do not wait for it or send it again; go on with what does not depend on it, then
        end the turn. A change there is a new family. ``requests`` of execution_read lists what you
        sent."""
        _, state = await _state()
        why = reason.strip() or NO_REASON
        if state.family is None:
            raise Refused(NO_FAMILY)
        locked = next(iter(state.family.protocols.values()))
        target_id = UUID(
            state.family.source_workspace_id if to == "design" else locked.data.workspace_id
        )
        reads = sorted({str(p.data.clean_version_id) for p in state.family.protocols.values()})
        before = await requests.asked_before(
            context.app_state, context.workspace_id, to, what, reads
        )
        async with study_writes(context.app_state, context.workspace_id) as db:
            workspace = await db.get(Workspace, context.workspace_id)
            target = await db.get(Workspace, target_id)
            if target is None or target.project_id != workspace.project_id or target.kind != to:
                raise Refused(f"the {to} Workspace of this family is unavailable: say in the draft "
                              "what is missing")  # fmt: skip
            request_id = before and before["requested"]
            if before and request_id in {q.get("request_id") for q in state.requests}:
                return _result(before)
            made = None if before else await objects.create_request(
                db, workspace, target, kind="data_request" if to == "data" else "scope_change",
                message=what.strip(), based_on=[], actor_user_id=context.user_id,
                extra={"why": why},
                by_agent=f"{context.role}:{context.model}",
            )  # fmt: skip
            row = await append_record(
                db, context.workspace_id, kind=REQUEST,
                payload={"family": state.family.ref, "to": to,
                         "request_id": request_id or made.object_id,
                         "what": what.strip(), "why": why, "reads": reads,
                         "summary": f"A request to the {to} Workspace: {what[:80]}"},
                actor_kind="agent", actor_user_id=context.user_id,
                actor_label=f"{context.role}:{context.model}",
            )  # fmt: skip
        if before:  # asked for an earlier family, and listed for this one now
            return _result(before)
        deliver(context.app_state, target_id)
        return _result({"requested": to, "request_id": made.object_id, "seq": row.seq})

    return [
        execution_read,
        report.writer("execution", overview, context, results.SECTIONS),
        execution_draft_conclusion,
        execution_request,
        execution_run,
        execution_final_check,
        execution_propose_deviation,
        execution_analyse,
        reviews.answer_tool(context),
    ]
