"""The assistant's tools in a design Workspace (ED spec, 6b.1 and section 6c).

The assistant explains and proposes; the researcher decides. It reads a design and what blocks
it, answers "why" from the standard and the Protocol, proposes a value for a decision (a
``design.suggested`` event the researcher accepts or not: BR-ED-15, the agent never writes a
decision of step B1 and never writes a number of the design), writes the run function and runs
the dry run within the standard's budget of fixes (BR-ED-19). It never submits, approves or
locks. Each tool acts for the session's researcher, with that researcher's rights on the design
(the designer, the member the question is assigned to, or the Project Manager: EX-ED-22)."""

from __future__ import annotations

import json
from typing import Any
from uuid import UUID

from logos_agent import Refused, Result, ToolSpec, tool
from logos_design import check as dry_check
from logos_design import own
from logos_design.explain import why
from logos_design.model import OwnMethod
from logos_design.phases import PLAN
from logos_design.problems import DesignError
from pydantic import ValidationError
from sqlalchemy import select

from management.core.errors import APIError
from management.core.roles import ProjectRole
from management.projects.models import ProjectMembership
from management.workspace.design import compute, decision, prepare, researcher, run, service
from management.workspace.design.agent import DECIDED, PHASE
from management.workspace.models import AgentSession, StudyRecord, Workspace
from management.workspace.record import (
    CAUSATION,
    CORE,
    Actor,
    append_record,
    parse,
    study_reads,
    study_writes,
)

DESIGN_INSTRUCTIONS = (
    "In this design Workspace you help a researcher, often a new one, design an experiment on "
    "tabular data step by step (the nine steps of the standard). Talk with them naturally: "
    "questions on research methods, statistics, their data or their project are welcome, and "
    "where it helps you tie the answer back to their design. If they ask about something "
    "unrelated, you may answer briefly when it is harmless, then offer to get back to the "
    "design; never lecture them about scope. Explain in plain words when asked why, from "
    "design_explain, with an example on their own data. Propose a value with design_suggest "
    "only when asked; never propose the smallest difference that matters: ask the questions "
    "that help them find it (who uses the result, how precise the measurement is). Never write "
    "a number of the design yourself. You may write the run function (each change waits for the "
    "researcher's approval) and run the dry run, then wait for it with design_dry_run_wait; "
    "when a dry run fails, fix the code within the tries the standard allows, and when the "
    "cause is in the plan, say what to change instead. You never submit, approve or lock a "
    "design. A question may end with a <screen> block: where the researcher is in the design, "
    "what they look at, what they asked about from the page, what they changed and did not "
    "save. Use it to know what 'this' means and to answer about what they see (their unsaved "
    "values are their current thinking, the saved design is what the tools read); never "
    "repeat the block back."
)

SUGGESTED = "design.suggested"
#: The assistant's draft of the researcher's answer to a critique item (step 9).
DRAFTED = "design.answer_drafted"
#: What the assistant may propose a value for; the researcher accepts it or not.
SUGGESTIBLE = (
    "level",
    "outcome",
    "primary_metric",
    "groups",
    "arms",
    "feature_sets",
    "variables",
    "features",
    "horizon",
    "target",
    # ed-1.2: the estimand's population and events, and where the margin comes from
    "population",
    "intercurrent",
    "sesoi_basis",
    # why values are missing, and subgroups declared before any result
    "missing_mechanism",
    "subgroups",
)


def _result(data: Any) -> Result:
    """A result of the design as one JSON text: names, states and texts of the design, never a
    row (the design routes hold the same rule), so the whole text is an allowed word."""
    text = json.dumps(data, ensure_ascii=False, default=str)
    return Result({"design": text}, words=["design", text])


def design_toolkit(context) -> list[ToolSpec]:
    actor = Actor("agent", context.user_id, f"{context.role}:{context.model}")

    def _wrong_design(design_id: str | None) -> str | None:
        if context.design_id is not None and design_id != context.design_id:
            return "This session is scoped to its open design."
        return None

    async def _load(db, design_id: str, *, for_update: bool = False):
        if problem := _wrong_design(design_id):
            raise Refused(problem)
        design = await service.design_of(db, context.workspace_id, design_id, for_update=for_update)
        workspace = await db.get(Workspace, context.workspace_id)
        if design is None:
            raise Refused(f"no design {design_id} in this Workspace: list them first")
        return workspace, design

    def _filled(design):
        try:
            return service.filled(design)
        except DesignError as error:
            raise Refused(error.message) from error

    async def _may_change(db, workspace, design) -> None:
        if context.design_id is not None and design.revision != context.design_base_seq:
            raise Refused(
                "The saved plan changed during this turn. Start a new turn from the design."
            )
        if design.status not in service.EDITABLE:
            raise Refused(f"the design is {design.status}: it waits for the Project Manager")
        role = await db.scalar(
            select(ProjectMembership.role_code).where(
                ProjectMembership.project_id == workspace.project_id,
                ProjectMembership.user_id == context.user_id,
                ProjectMembership.status == "active",
            )
        )
        if role == ProjectRole.MANAGER or design.created_by == str(context.user_id):
            return
        key = f"{design.question.object_id}:{design.question.version}"
        for item in await service.assignments_of(db, context.workspace_id):
            if item["question_key"] == key and item["assignee_user_id"] == str(context.user_id):
                return
        raise Refused("only the designer, the assigned member or the Project Manager changes it")

    @tool(reads_outcome=False, changes_data=False, decision=False, title="Đọc các bản thiết kế")
    async def design_list() -> Result:
        """The designs of this Workspace: id, title, status, question."""
        async with study_reads(context.app_state, context.workspace_id) as db:
            if context.design_id is None:
                found = await service.designs_of(db, context.workspace_id)
            else:
                _, design = await _load(db, context.design_id)
                found = [design]
        return _result(
            [
                {
                    "id": d.object_id,
                    "title": d.title,
                    "status": d.status,
                    "question": d.question.text,
                }
                for d in found
            ]
        )

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        title="Đọc bản thiết kế {design_id}",
    )
    async def design_read(design_id: str) -> Result:
        """Read the saved outcome and its positive class, the researcher's decisions, what the
        standard filled, the blocking problems, the dry run and the critique."""
        async with study_reads(context.app_state, context.workspace_id) as db:
            _, design = await _load(db, design_id)
        made = _filled(design)
        data = design.data
        column = (made.protocol.decisions.outcome if made else None) or data.outcome
        outcome = {
            "column": column,
            "kind": data.outcome_kind if column == data.outcome else None,
            "positive_class": data.positive_class if column == data.outcome else None,
        }
        if made is None:
            return _result(
                {"status": design.status, "outcome": outcome, "decisions": None, "next": "B1"}
            )
        p = made.protocol
        dry_data = p.dry_run.provenance.get("data") if p.dry_run else None
        blockers = [
            {"code": x.code, "field": x.field, "message": x.message}
            for x in made.problems
            if x.blocking
        ]
        return _result(
            {
                "status": design.status,
                "question": p.question.text,
                "question_type": p.question_type,
                "outcome": outcome,
                "decisions": p.decisions.model_dump(mode="json"),
                "level": p.level,
                **(
                    {
                        "ceiling": p.ceiling.model_dump(mode="json"),
                        "base_seq": design.revision,
                        "evidence": p.question.model_dump(mode="json"),
                        "columns": [c.model_dump(mode="json") for c in data.columns],
                    }
                    if context.design_id is None
                    else {}
                ),
                "matrix": [c.model_dump(mode="json") for c in p.matrix],
                "validation": p.validation.scheme,
                "rule": p.analysis.rule.said(),
                "blocking": blockers,
                "dry_run": None
                if p.dry_run is None
                else {
                    "status": p.dry_run.status,
                    "problems": [f.model_dump(mode="json") for f in p.dry_run.problems],
                    "configs": [c.model_dump(mode="json") for c in p.dry_run.configs],
                    "data": None
                    if not dry_data
                    else {
                        "part": dry_data.get("part"),
                        "rows": dry_data.get("rows"),
                        "sealed_rows_untouched": dry_data.get("sealed_rows_untouched"),
                        "outcome_shuffled": dry_data.get("outcome_shuffled_with_seed") is not None,
                    },
                },
                "critique_open": [
                    i.model_dump(mode="json")
                    for i in (p.critique.items if p.critique else [])
                    if i.verdict != "pass" and i.resolution is None
                ],
            }
        )

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        title="Giải thích {field} của {design_id}",
    )
    async def design_explain(design_id: str, field: str) -> Result:
        """Why the design holds what it holds for a field (a decision such as primary_metric, or
        a part such as validation.scheme or analysis.rule): who set it, why, what was not allowed,
        and what its step teaches. Answer the researcher from this, in plain words."""
        async with study_reads(context.app_state, context.workspace_id) as db:
            _, design = await _load(db, design_id)
        made = _filled(design)
        return _result(why(None if made is None else made.protocol, field))

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        title="Gợi ý {field} cho {design_id}",
    )
    async def design_suggest(design_id: str, field: str, value_json: str, why_text: str) -> Result:
        """Propose a value for one decision of step B1 (``value_json``: the value as JSON), with
        why. It waits for the researcher, who accepts it into their decisions or not; it never
        changes the design by itself. Never propose the smallest difference that matters (sesoi):
        that number is the researcher's alone. When the question compares what columns add (a
        reduced model against one that reads more), propose ``feature_sets``: a list of
        ``{"id", "label", "columns"}``, smallest first, each holding the one before; one model
        reads each set and the smallest is compared with the constant baseline."""
        if field not in SUGGESTIBLE:
            raise Refused("propose one of: " + ", ".join(SUGGESTIBLE))
        try:
            value = json.loads(value_json)
        except json.JSONDecodeError as error:
            raise Refused("value_json is not JSON") from error
        async with study_writes(context.app_state, context.workspace_id) as db:
            workspace, design = await _load(db, design_id, for_update=True)
            await _may_change(db, workspace, design)
            row = await append_record(
                db,
                context.workspace_id,
                kind=SUGGESTED,
                payload={
                    "summary": f"Gợi ý cho {field}, chờ người nghiên cứu.",
                    "field": field,
                    "value": value,
                    "why": why_text[:1200],
                },
                actor_kind="agent",
                actor_user_id=context.user_id,
                actor_label=actor.label,
                object_id=design_id,
                object_kind=service.KIND,
            )
        return _result({"suggested": field, "waits_for": "the researcher", "seq": str(row.seq)})

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        title="Soạn câu trả lời cho mục phản biện {item_id}",
    )
    async def design_draft_answer(
        design_id: str, item_id: str, resolution: str, answer_text: str
    ) -> Result:
        """Draft the researcher's answer to one critique item (step 9): resolution 'limit' with
        the reason they could defend to their committee (20 characters at least), or 'fixed'
        with what they changed at which step. It waits for the researcher, who uses it or not; it
        never answers the item by itself. An item that blocks is fixed, never accepted as a
        limit."""
        if resolution not in ("limit", "fixed"):
            raise Refused("resolution is 'limit' or 'fixed'")
        text = answer_text.strip()
        if resolution == "limit" and len(text) < 20:
            raise Refused("a limit needs a reason of at least 20 characters")
        async with study_writes(context.app_state, context.workspace_id) as db:
            workspace, design = await _load(db, design_id, for_update=True)
            await _may_change(db, workspace, design)
            made = _filled(design)
            critique = None if made is None else made.protocol.critique
            item = next((i for i in (critique.items if critique else []) if i.id == item_id), None)
            if item is None:
                raise Refused(f"no critique item {item_id}: read the design first")
            if item.blocking and resolution == "limit":
                raise Refused(
                    "this item blocks: it is fixed at its step, never accepted as a limit"
                )
            await append_record(
                db,
                context.workspace_id,
                kind=DRAFTED,
                payload={
                    "summary": f"Bản soạn câu trả lời cho {item_id}, chờ người nghiên cứu.",
                    "item_id": item_id,
                    "resolution": resolution,
                    "text": text[:1200],
                },
                actor_kind="agent",
                actor_user_id=context.user_id,
                actor_label=actor.label,
                object_id=design_id,
                object_kind=service.KIND,
            )
        return _result({"drafted": item_id, "waits_for": "the researcher"})

    # the code a design runs changes only with the researcher's approval: the call waits for it
    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=True,
        title="Viết hàm chạy cho {design_id}",
        refuses=lambda arguments: _wrong_design(arguments.get("design_id")),
    )
    async def design_write_run_function(design_id: str, source: str, why_text: str) -> Result:
        """Replace the run function of a draft. It defines build(config_id, seed) returning an
        UNFITTED estimator for each configuration of the matrix; every step that learns is a step
        of the estimator; it reads no file and computes no metric (the platform fits and scores).
        Start from the platform's function (design_read_run_function gives it as
        platform_source); writing that text unchanged goes back to the platform's function. Run
        the dry run after."""
        if problem := _wrong_design(design_id):
            raise Refused(problem)
        found = dry_check.static(source)
        if found:
            raise Refused("; ".join(p.message for p in found))
        async with study_writes(context.app_state, context.workspace_id) as db:
            workspace, design = await _load(db, design_id, for_update=True)
            await _may_change(db, workspace, design)
            made = _filled(design)
            back = made is not None and source.strip() == service.platform_run(made).strip()
            row = await append_record(
                db,
                context.workspace_id,
                kind="design.run_function",
                payload={
                    "summary": "Trở lại hàm chạy của nền tảng."
                    if back
                    else "Hàm chạy do agent viết.",
                    "source": source,
                    "by": "platform" if back else "agent",
                    "why": why_text[:1200],
                },
                actor_kind="agent",
                actor_user_id=context.user_id,
                actor_label=actor.label,
                object_id=design_id,
                object_kind=service.KIND,
            )
            if context.design_id is not None:
                session = await db.get(AgentSession, context.session_id)
                session.design_base_seq = row.seq
        if context.design_id is not None:
            context.design_base_seq = row.seq
        return _result(
            {"written": dry_check.sha256(source)[:12], "platform": "yes" if back else "no"}
        )

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        title="Đọc hàm chạy của {design_id}",
    )
    async def design_read_run_function(design_id: str) -> Result:
        """The run function of the draft (the platform's unless one was written), and the
        platform's own function built from the plan when another one is in use."""
        async with study_reads(context.app_state, context.workspace_id) as db:
            _, design = await _load(db, design_id)
        made = _filled(design)
        if made is None:
            raise Refused("the design has no decisions yet")
        found = {"source": service.run_source(design, made), "by": design.run_by}
        if design.run_source is not None:
            found["platform_source"] = service.platform_run(made)
        return _result(found)

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        title="Chạy thử khô {design_id}",
    )
    async def design_dry_run(design_id: str) -> Result:
        """Start the dry run (step B5) of a draft: the run function on one split of the
        development rows with the outcome shuffled. It shows no result. Read the design after it
        ended (design_dry_run_wait); a failed run may be fixed only as often as the standard's
        budget allows."""
        async with study_writes(context.app_state, context.workspace_id) as db:
            workspace, design = await _load(db, design_id, for_update=True)
            await _may_change(db, workspace, design)
            made = _filled(design)
            if made is None:
                raise Refused("the design has no decisions yet")
            try:
                started = await run.begin(context.app_state, db, workspace, design, made, actor)
            except run.Blocked as blocked:
                raise Refused(blocked.problems[0].message) from blocked
            except APIError as error:
                raise Refused(error.message) from error
        return _result({"job": started["job_id"], "attempt": str(started["attempt"])})

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        title="Chờ chạy thử khô {design_id}",
    )
    async def design_dry_run_wait(design_id: str) -> Result:
        """Wait for the dry run of a design to end (a few minutes at most) and read how it ended:
        the status, each failing configuration with its error and line, the leakage checks that
        did not pass, and the tries left. Start it first with design_dry_run."""
        import asyncio

        from logos_design.standard import load

        limit = int(load().execution["timeout_seconds"]) * 2 + 120
        waited = 0
        while True:
            async with study_reads(context.app_state, context.workspace_id) as db:
                _, design = await _load(db, design_id)
            if not run.running(design) or waited >= limit:
                break
            await asyncio.sleep(5)
            waited += 5
        made = _filled(design)
        if made is None:
            raise Refused("the design has no decisions yet")
        dry = made.protocol.dry_run
        allowed = 1 + int(load(made.protocol.standard).budgets["dry_run_fixes"])
        used = len(run.failures(design, made.protocol))
        if run.running(design):
            return _result({"status": "still running", "tries_used": used, "tries": allowed})
        if dry is None:
            return _result({"status": "no dry run of this version", "tries_used": used})
        return _result(
            {
                "status": dry.status,
                "failing": [
                    {"config": c.id, "error": c.error, "line": c.line}
                    for c in dry.configs
                    if not c.ok
                ],
                "leakage": [
                    {"code": x.code, "status": x.status, "detail": x.detail}
                    for x in dry.leakage
                    if x.status in ("fail", "warn")
                ],
                "problems": [p.message for p in dry.problems],
                "tries_used": used,
                "tries": allowed,
            }
        )

    field_phases = {
        "outcome": "estimand", "groups": "estimand", "variables": "estimand",
        "features": "estimand", "horizon": "estimand", "population": "estimand",
        "intercurrent": "estimand", "primary_metric": "analysis", "arms": "analysis",
        "feature_sets": "analysis", "missing_mechanism": "analysis", "target": "decision",
        "sesoi_basis": "decision", "subgroups": "robustness",
    }  # fmt: skip

    def _values(field, value_json, why_text):
        if field not in field_phases or field not in SUGGESTIBLE:
            raise Refused("The researcher owns SESOI and level. Choose a suggestible design field.")
        if not why_text.strip():
            raise Refused("Give the reason for this decision.")
        try:
            return {field: json.loads(value_json)}
        except json.JSONDecodeError as error:
            raise Refused("value_json is not JSON.") from error

    async def _phase_for(db, expected):
        from logos_data.objects import PhaseEntered

        found = await db.scalars(
            select(StudyRecord.payload)
            .where(
                StudyRecord.workspace_id == context.workspace_id,
                StudyRecord.kind == PHASE,
            )
            .order_by(StudyRecord.seq.desc())
        )
        entry = next(
            (item for body in found if isinstance(item := parse(body[CORE]), PhaseEntered)), None
        )
        current = entry.phase if entry is not None else PLAN.first
        if expected != current:
            raise Refused(f"This decision belongs to {expected}. The Workspace is in {current}.")

    async def _preview(design_id: str, field: str, value_json: str, why_text: str, refs: list[str]):
        values = _values(field, value_json, why_text)
        async with study_reads(context.app_state, context.workspace_id) as db:
            workspace, design = await _load(db, design_id)
            await _may_change(db, workspace, design)
            await _phase_for(db, field_phases[field])
            after = decision.changed(design, values)
            result = await decision.compare(db, workspace, design, after)
            result.data["base_seq"] = design.revision
            return result

    @tool(
        reads_outcome=False, changes_data=False, decision=True,
        title="Design decision for {field}", preview=_preview,
        refuses=lambda arguments: "The researcher owns SESOI and level."
        if arguments.get("field") in ("sesoi", "level") else None,
    )  # fmt: skip
    async def design_decide(
        design_id: str, field: str, value_json: str, why_text: str, refs: list[str]
    ) -> Result:
        """Record a proposed design field after the researcher sees and approves its impact."""
        values = _values(field, value_json, why_text)
        async with study_writes(context.app_state, context.workspace_id) as db:
            workspace, design = await _load(db, design_id, for_update=True)
            await _may_change(db, workspace, design)
            await _phase_for(db, field_phases[field])
            started = await db.get(StudyRecord, CAUSATION.get()) if CAUSATION.get() else None
            card = None
            if started is not None:
                card = await db.scalar(
                    select(StudyRecord.payload)
                    .where(
                        StudyRecord.workspace_id == context.workspace_id,
                        StudyRecord.kind == "approval.requested",
                        StudyRecord.payload["session_id"].as_string() == str(context.session_id),
                        StudyRecord.payload["turn_id"].as_string() == started.payload["turn_id"],
                        StudyRecord.payload["call_id"].as_string() == started.payload["call_id"],
                    )
                    .order_by(StudyRecord.seq.desc())
                    .limit(1)
                )
            shown = ((card or {}).get("preview") or {}).get("base_seq")
            if shown != design.revision:
                raise Refused("The design changed since the impact preview. Propose it again.")
            after = decision.changed(design, values)
            await decision.compare(db, workspace, design, after)
            row = await append_record(
                db, context.workspace_id, kind=DECIDED,
                payload={
                    "decisions": after.decisions.model_dump(mode="json"),
                    "accepted": list(dict.fromkeys([*design.accepted, field])),
                    "summary": f"Approved design decision: {field}",
                    "field": field, "value": values[field], "why": why_text.strip()[:2000],
                    "refs": list(dict.fromkeys(refs)), "set_by": "agent",
                    "approved_by": str(context.user_id),
                },
                actor_kind="agent", actor_user_id=context.user_id, actor_label=actor.label,
                object_id=design_id, object_kind=service.KIND,
            )  # fmt: skip
        return _result({"decided": field, "seq": row.seq})

    @tool(reads_outcome=False, changes_data=False, decision=False, title="Critique the protocol")
    async def design_critique(design_id: str) -> Result:
        """Ask the independent critic to review the current protocol."""
        from management.workspace.design.routes import _filled_or_refused, critique_design

        async with study_reads(context.app_state, context.workspace_id) as db:
            workspace, design = await _load(db, design_id)
            await _may_change(db, workspace, design)
            await _phase_for(db, "lock")
            made = await _filled_or_refused(db, workspace.project_id, design)
        try:
            await critique_design(context.app_state, workspace, design, made, context.user_id)
        except APIError as error:
            raise Refused(error.message) from error
        return _result(
            {"critiqued": design_id, "next": "Read the current critique with design_read."}
        )

    @tool(
        reads_outcome=False, changes_data=False, decision=True,
        title="Declare own {kind} {id}",
    )  # fmt: skip
    async def design_own_method(
        design_id: str, kind: str, id: str, label: str, learns: bool, why_text: str, refs: list[str]
    ) -> Result:
        """Declare a method outside the menu. Its implementation belongs in the run function."""
        try:
            method = OwnMethod(id=id, kind=kind, label=label, learns=learns, why=why_text.strip())
        except ValidationError as error:
            raise Refused(str(error.errors()[0]["msg"])) from error
        async with study_writes(context.app_state, context.workspace_id) as db:
            workspace, design = await _load(db, design_id, for_update=True)
            await _may_change(db, workspace, design)
            await _phase_for(db, "analysis")
            methods = list(design.decisions.own_methods) if design.decisions else []
            if any(m.id == method.id for m in methods):
                raise Refused("This own-method ID is already declared.")
            proposed = decision.changed(design, {"own_methods": [*methods, method]})
            if problems := own.plan_problems(proposed.decisions, design.question.question_type):
                raise Refused(problems[0].message)
            await append_record(
                db, workspace.id, kind=DECIDED,
                payload={
                    "decisions": proposed.decisions.model_dump(mode="json"),
                    "accepted": design.accepted, "field": "own_methods",
                    "summary": f"Declared own {kind}: {label}", "set_by": "agent",
                    "why": method.why, "refs": list(dict.fromkeys(refs)),
                    "approved_by": str(context.user_id),
                },
                actor_kind="agent", actor_user_id=context.user_id, actor_label=actor.label,
                object_id=design_id, object_kind=service.KIND,
            )  # fmt: skip
        return _result({"declared": f"own:{id}"})

    return [
        design_list,
        design_read,
        design_explain,
        *(
            [design_suggest]
            if context.design_id is not None
            else [
                design_decide,
                design_own_method,
                design_critique,
                *compute.toolkit(context),
                *prepare.toolkit(context),
                *researcher.toolkit(
                    context,
                    _load,
                    _may_change,
                    _phase_for,
                ),
            ]
        ),
        design_draft_answer,
        design_read_run_function,
        design_write_run_function,
        design_dry_run,
        design_dry_run_wait,
    ]


async def suggestions_of(db, workspace_id: UUID, design_id: str) -> list[dict[str, Any]]:
    """The assistant's proposals for a design, the latest per field."""
    from management.workspace.models import StudyRecord

    rows = await db.scalars(
        select(StudyRecord)
        .where(
            StudyRecord.workspace_id == workspace_id,
            StudyRecord.object_id == design_id,
            StudyRecord.kind == SUGGESTED,
        )
        .order_by(StudyRecord.seq)
    )
    latest: dict[str, dict[str, Any]] = {}
    for row in rows:
        latest[row.payload["field"]] = {
            "field": row.payload["field"],
            "value": row.payload["value"],
            "why": row.payload.get("why"),
            "by": row.actor_label,
            "seq": row.seq,
        }
    return list(latest.values())
