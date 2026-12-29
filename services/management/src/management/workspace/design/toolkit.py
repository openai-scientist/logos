"""The assistant's tools in a design Workspace.

The assistant reads a design and what blocks it, answers "why" from the standard and the Protocol,
writes the run function and runs the dry run within the standard's budget of fixes. In a session
bound to one design it proposes a value (a ``design.suggested`` event the researcher accepts or
not). In the Workspace's own session it fills the plan in itself, recorded as its choice, and only
a value that changes the question waits for the researcher (``decision.asks_another``). It never
submits, approves or locks. Each tool acts for the session's researcher, with that researcher's
rights on the design (the designer, the member the question is assigned to, or the Project
Manager)."""

from __future__ import annotations

import json
from typing import Annotated, Any, Literal
from uuid import UUID

from logos_agent import Refused, Result, ToolSpec, tool
from logos_design import check as dry_check
from logos_design import critique as review
from logos_design import own
from logos_design.brief import label as field_label
from logos_design.decide import roles
from logos_design.explain import STEP_OF, why
from logos_design.model import OwnMethod
from logos_design.problems import DesignError
from pydantic import BaseModel, Field, ValidationError
from sqlalchemy import select

from management.core.errors import APIError
from management.core.roles import ProjectRole
from management.projects.models import ProjectMembership
from management.workspace import report
from management.workspace.design import (
    aggregates,
    compute,
    decision,
    facts,
    prepare,
    researcher,
    run,
    service,
)
from management.workspace.design import results as design_results
from management.workspace.design.agent import DECIDED
from management.workspace.models import AgentSession, StudyRecord, Workspace
from management.workspace.record import (
    Actor,
    append_record,
    study_reads,
    study_writes,
)

DESIGN_INSTRUCTIONS = (
    "In this design Workspace you help a researcher, often a new one, design an experiment on "
    "tabular data step by step (the nine steps of the standard). Talk with them naturally: "
    "questions on research methods, statistics, their data or their project are welcome, and "
    "where it helps you tie the answer back to their design. If they ask about something "
    "unrelated, you may answer briefly when it is harmless, then offer to get back to the "
    "design; never lecture them about scope. Explain when asked why, from "
    "design_explain, with an example on their own data. Propose a value with design_suggest "
    "only when asked; never propose the smallest difference that matters: ask the questions "
    "that help them find it (who uses the result, how precise the measurement is). Never write "
    "a number of the design yourself. You may write the run function and run "
    "the dry run, then wait for it with design_dry_run_wait; "
    "when a dry run fails, fix the code within the tries the standard allows, and when the "
    "cause is in the plan, say what to change instead. You never submit, approve or lock a "
    "design. A question may end with a <screen> block: where the researcher is in the design, "
    "what they look at, what they asked about from the page, what they changed and did not "
    "save. Use it to know what 'this' means and to answer about what they see (their unsaved "
    "values are their current thinking, the saved design is what the tools read); never "
    "repeat the block back. When the researcher asks what the design adds up to, read it with "
    "design_overview; write or rewrite the report over it with design_write_report."
)

SUGGESTED = "design.suggested"
#: The assistant's draft of the researcher's answer to a critique item (the lock step).
DRAFTED = "design.answer_drafted"
#: What the assistant may propose a value for; the researcher accepts it or not.
SUGGESTIBLE = (
    "level",
    "outcome",
    "primary_metric",
    "groups",
    "arms",
    "feature_sets",
    "full_against_baseline",
    "variables",
    "features",
    "horizon",
    "target",
    # the estimand's population and events, and where the margin comes from
    "population",
    "intercurrent",
    "sesoi_basis",
    # how the units came to be in their group, which decides what doubts hold
    "assignment",
    # why values are missing, and subgroups declared before any result
    "missing_mechanism",
    "subgroups",
    # how the plan tells the rival explanations apart
    "rival_checks",
)
#: the agent reads the fields in the call's schema; another one is refused with where it is set
Suggestible = Annotated[str, Field(json_schema_extra={"enum": list(SUGGESTIBLE)})]


class AnswerItem(BaseModel):
    """The draft of one critique item's answer."""

    item_id: str
    resolution: Literal["limit", "fixed", "answered"]
    answer_text: str


def _result(data: Any) -> Result:
    """A result of the design as one JSON text: names, states and texts of the design, never a
    row (the design routes hold the same rule), so the whole text is an allowed word."""
    text = json.dumps(data, ensure_ascii=False, default=str)
    return Result({"design": text}, words=["design", text])


def _adjustment(decisions) -> dict[str, Any]:
    """The columns the main comparison holds equal, and those its answers leave out."""
    found = roles(decisions)
    left_out = [column for column, role in found.items() if role != "confounder"]
    said: dict[str, Any] = {
        "held_equal": [column for column, role in found.items() if role == "confounder"],
        "left_out": left_out,
    }
    if left_out:
        said["to_hold_one_equal"] = (
            'Only before "yes" with changed_by_exposure "no" is held equal. If a column left out '
            "shows how the groups differed at the start, answer so and write what is uncertain "
            "about its timing as a limitation. Leaving it out is no safe side: where somebody "
            "chose the groups, the main number then surely carries what they went by. That no "
            "source gives the hour is no evidence that it came after. The platform then fits "
            "the comparison and fills missing values itself: no other Workspace has to build it."
        )
    return said


#: how the platform's code compares two groups with columns held equal (``sandbox/harness.py``):
#: a live design asked Data twice, which cannot know
HELD_EQUAL_BY = (
    "A row with no outcome or in neither group is left out. An empty cell of a column held equal "
    "is filled, a number with its median and a category with a level of its own, so every other "
    "row stays; where any was empty the full rows alone run beside it. A number enters "
    "as a curve, not a straight line. The platform's code does all this: Data does not hold it."
)
#: said with the assignment and the rivals' checks while the main comparison holds nothing equal
CRUDE = (
    "The main comparison, the one the rule reads, holds no column equal. That is right where a "
    "draw made the groups. Where somebody chose who was in which, the crude difference mixes the "
    "effect with how the groups differed at the start: hold equal, with `variables`, the columns "
    "that say how each case looked when it was chosen. The crude comparison is then shown beside "
    "it, and a rival's check does not take its place: what is read first is the main number. A "
    "doubt about the hour a column was measured is a limitation, not a reason to keep the crude "
    "number as the main one, which is surely mixed."
)


def design_toolkit(context) -> list[ToolSpec]:
    actor = Actor("agent", context.user_id, f"{context.role}:{context.model}")

    async def overview() -> dict[str, Any] | None:
        from management.workspace.design.reading import gathered

        async with study_reads(context.app_state, context.workspace_id) as db:
            workspace = await db.get(Workspace, context.workspace_id)
        # what Execution measured is withheld: a design never reads a result (no peeking)
        made = await gathered(context.app_state, workspace, actor, withheld=True)
        return made["overview"]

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
        # every tool reads the data as the phases and routes do, with the looks design_compute
        # recorded: else a dry run is kept under another plan than the one the phase checks
        design.data = await facts.with_current_exposure(db, workspace.project_id, design.data)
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

    @tool(reads_outcome=False, changes_data=False, decision=False, title="Read the plans")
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
        title="Read the plan",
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
                {
                    "status": design.status,
                    "outcome": outcome,
                    "decisions": None,
                    "data_state": facts.data_state(data),
                    "next": "decisions",
                }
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
                "data_state": facts.data_state(data),
                "matrix": [c.model_dump(mode="json") for c in p.matrix],
                # what the locked plan computes and compares with the rule, whatever a label says
                "main_analysis": {
                    "adjusted_for": list(p.adjust_for),
                    "estimator": p.estimator.model_dump(mode="json") if p.estimator else None,
                    **(
                        {"how": HELD_EQUAL_BY}
                        if p.adjust_for
                        and p.missing is not None
                        and p.missing.primary != "complete_case"
                        else {}
                    ),
                },
                # carried out after the lock beside the main analysis: never rows of the matrix
                "checks_beside_it": [f"{f.name}: {f.change}" for f in p.forks if f.kept],
                "validation": p.validation.scheme,
                "rule": p.analysis.rule.said(),
                "blocking": blockers,
                "dry_run": None
                if p.dry_run is None
                else {
                    "status": p.dry_run.status,
                    # a change of the plan drops the rehearsal, so the one shown is of this version
                    "of": "this plan as it stands now",
                    "ended": next(
                        (
                            str(d["at"])[:19]
                            for d in reversed(design.dry_runs)
                            if d["plan_hash"] == p.dry_run.plan_hash
                        ),
                        None,
                    ),
                    "problems": [f.model_dump(mode="json") for f in p.dry_run.problems],
                    "configs": [c.model_dump(mode="json") for c in p.dry_run.configs],
                    "calibration": p.dry_run.calibration,
                    "data": None
                    if not dry_data
                    else {
                        "part": dry_data.get("part"),
                        "rows": dry_data.get("rows"),
                        "sealed_rows_untouched": dry_data.get("sealed_rows_untouched"),
                        "outcome_shuffled": dry_data.get("outcome_shuffled_with_seed") is not None,
                    },
                },
                # what the question asked for and the plan does not simply keep
                "received": [
                    r.model_dump(mode="json", exclude_none=True)
                    for r in p.received
                    if r.state != "kept"
                ],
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
        title="Explain one part of the plan",
    )
    async def design_explain(design_id: str, field: str) -> Result:
        """Why the design holds what it holds for a field (a decision such as primary_metric, or
        a part such as validation.scheme or analysis.rule): who set it, why, what was not allowed,
        and what its step teaches. Answer the researcher from this."""
        if not field.startswith(tuple(STEP_OF)):
            raise Refused(f"no field {field}: one of {', '.join(sorted(STEP_OF))}")
        async with study_reads(context.app_state, context.workspace_id) as db:
            _, design = await _load(db, design_id)
        made = _filled(design)
        return _result(why(None if made is None else made.protocol, field))

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        title="Suggest one part of the plan",
    )
    async def design_suggest(design_id: str, field: str, value_json: str, why_text: str) -> Result:
        """Propose a value for one decision (``value_json``: the value as JSON), with
        why. It waits for the researcher, who accepts it into their decisions or not; it never
        changes the design by itself. Never propose the smallest difference that matters (sesoi):
        that number is the researcher's alone. When the question compares what columns add (a
        reduced model against one that reads more), propose ``feature_sets``: a list of
        ``{"id", "label", "columns"}``, smallest first, each holding the one before; one model
        reads each set and the smallest is compared with the constant baseline; with
        ``full_against_baseline`` true the largest is too."""
        if field not in SUGGESTIBLE:
            raise Refused("propose one of: " + ", ".join(SUGGESTIBLE))
        try:
            value = json.loads(value_json)
        except json.JSONDecodeError as error:
            raise Refused("value_json is not JSON") from error
        async with study_writes(context.app_state, context.workspace_id) as db:
            workspace, design = await _load(db, design_id, for_update=True)
            await _may_change(db, workspace, design)
            # what the plan cannot take is refused here with its shape: the researcher would
            # accept it and be told only that a field is missing
            decision.changed(design, {field: value})
            row = await append_record(
                db,
                context.workspace_id,
                kind=SUGGESTED,
                payload={
                    "summary": f"Suggested, for you to decide: {field_label(field)}.",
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
        title="Answer the points of the review",
    )
    async def design_draft_answer(design_id: str, answers: list[AnswerItem]) -> Result:
        """Answer the critique items (the lock step), every one in one call: resolution 'limit'
        with the reason (20 characters at least), 'fixed' with what changed at which step, once
        the plan has changed, or 'answered' with the evidence that the point does not hold here,
        or with where the plan already covers it: the reviewer may be wrong. The independent
        reviewer then reads each answer 'fixed' or 'answered' against the plan and says whether
        it is settled (``checked``); for an item that blocks and
        that the plan already covers, answer 'fixed' with where the plan does it. Each is
        recorded as your answer; the researcher reads them
        before the lock and may change any. A change of the question itself is theirs: that
        answer waits for them. One that cannot be taken is refused alone, with why. An item that
        blocks is fixed, never accepted as a limit. An item whose verdict is 'fix' can usually be
        settled in the plan (a value left open, a secondary result with no threshold; a doubt about
        the model's form, the overlap of the groups or a few extreme rows, by a method of your own
        run beside the main one, design_own_method with ``beside``): change the plan, and answer
        'limit' only when nothing in the data and no code you could write allows it, saying what
        you tried. Left as a limit it is reported as a known flaw."""
        if not answers:
            raise Refused("give at least one answer")
        drafted: list[str] = []
        waiting: list[str] = []
        refused: dict[str, str] = {}
        flaws: list[str] = []
        async with study_writes(context.app_state, context.workspace_id) as db:
            workspace, design = await _load(db, design_id, for_update=True)
            await _may_change(db, workspace, design)
            made = _filled(design)
            critique = None if made is None else made.protocol.critique
            items = {i.id: i for i in (critique.items if critique else [])}
            now = None if made is None else dry_check.content_hash(made.protocol)

            def unchanged(item_id: str) -> bool:
                return service.finding_basis(design, item_id) == now

            for answer in answers:
                item, text = items.get(answer.item_id), answer.answer_text.strip()
                limit, given = answer.resolution == "limit", answer.resolution
                if given == "answered" and item is not None and item.blocking:
                    given = "fixed"  # the reviewer reads where the plan does it
                if item is None:
                    why_not = "no such critique item: read the design first"
                elif limit and item.blocking:
                    why_not = "this item blocks: it is fixed at its step, never accepted as a limit"
                elif given != "fixed" and len(text) < 20:
                    what = "a limit" if limit else "an answer"
                    why_not = f"{what} needs a reason of at least 20 characters"
                elif (
                    given == "fixed"
                    and item.source == "critic"
                    and not item.blocking  # the critic itself reads the reason of one that blocks
                    and unchanged(item.id)
                ):
                    why_not = (
                        "the plan has not changed since this note: change it, or answer "
                        "'answered' with the evidence or with where the plan covers it"
                    )
                else:
                    why_not = None
                if why_not is not None:
                    refused[answer.item_id] = why_not
                    continue
                # beside a researcher who works the design by hand, an answer is a suggestion
                if context.design_id is None and item.id != review.PROMISE:
                    await append_record(
                        db,
                        context.workspace_id,
                        kind="design.critique_answered",
                        payload={
                            "summary": "The assistant answered a point of the review.",
                            "item_id": item.id,
                            "resolution": given,
                            "reason": text[:1200],
                            "text_sha256": review.text_hash(item.text),
                            "set_by": "agent",
                        },
                        actor_kind="agent",
                        actor_user_id=context.user_id,
                        actor_label=actor.label,
                        object_id=design_id,
                        object_kind=service.KIND,
                    )
                    drafted.append(item.id)
                    if limit and item.verdict == "fix":
                        flaws.append(item.id)
                    continue
                await append_record(
                    db,
                    context.workspace_id,
                    kind=DRAFTED,
                    payload={
                        "summary": "A draft answer to a point of the review, for you to decide.",
                        "item_id": item.id,
                        "resolution": given,
                        "text": text[:1200],
                    },
                    actor_kind="agent",
                    actor_user_id=context.user_id,
                    actor_label=actor.label,
                    object_id=design_id,
                    object_kind=service.KIND,
                )
                waiting.append(item.id)
        if not drafted and not waiting:
            raise Refused("; ".join(f"{k}: {v}" for k, v in refused.items()))
        said: dict[str, Any] = {"answered": drafted}
        fixed = {a.item_id for a in answers if a.resolution != "limit"}
        if any(items[i].source == "critic" for i in drafted if i in fixed):
            from management.workspace.design.routes import check_fixes

            try:
                found = await check_fixes(context.app_state, workspace, design_id, context.user_id)
            except APIError as error:
                said["checked"] = f"the reviewer could not read the fixes: {error.message}"
            else:
                said["checked"] = found["checks"] or found.get("reason")
        if waiting:
            said["waits_for_the_researcher"] = waiting
        if refused:
            said["refused"] = refused
        if flaws:
            said["note"] = (
                f"The reviewer asked for a fix of {', '.join(flaws)}. The package will report it "
                "as asked to be fixed and left as it is. If a change of the plan settles it, make "
                "the change instead; an analysis it asks for that the menu lacks is one you can "
                "write beside the main one (design_own_method, ``beside``)."
            )
        return _result(said)

    # code is no question for the researcher: it is checked and rehearsed, and they read what the
    # plan does before it is locked
    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=True,
        title="Write the code of the run",
        waits=lambda _arguments: False,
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
                    "summary": "The run uses the platform's own code again."
                    if back
                    else "The assistant wrote the code of the run.",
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
        title="Read the code of the run",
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
        title="Rehearse the plan on made-up results",
    )
    async def design_dry_run(design_id: str) -> Result:
        """Start the dry run of a draft: the run function on one split of the
        development rows with the outcome shuffled. It shows no result. For a prediction to
        be confirmed on sealed rows, it then also measures, on the real development outcome, how
        much the score varies, and keeps that spread alone. Read the design after it
        ended (design_dry_run_wait). Tries are counted for one plan with one code: a repair of
        either starts them again."""
        async with study_writes(context.app_state, context.workspace_id) as db:
            workspace, design = await _load(db, design_id, for_update=True)
            await _may_change(db, workspace, design)
            made = _filled(design)
            if made is None:
                raise Refused("the design has no decisions yet")
            try:
                started = await run.begin(context.app_state, db, workspace, design, made, actor)
            except run.Blocked as blocked:
                raise Refused(" ".join(p.message for p in blocked.problems)) from blocked
            except APIError as error:
                raise Refused(error.message) from error
        return _result({"job": started["job_id"], "attempt": str(started["attempt"])})

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        title="Wait for the rehearsal",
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
                "calibration": dry.calibration,
                "tries_used": used,
                "tries": allowed,
            }
        )

    def _values(field, value_json, why_text):
        if field not in SUGGESTIBLE:
            raise Refused(
                "field is one of: " + ", ".join(SUGGESTIBLE) + "; the SESOI is set with "
                "design_propose_sesoi"
            )
        if not why_text.strip():
            raise Refused("Give the reason for this decision.")
        try:
            return {field: json.loads(value_json)}
        except json.JSONDecodeError as error:
            raise Refused("value_json is not JSON.") from error

    async def _preview(design_id: str, field: str, value_json: str, why_text: str, refs: list[str]):
        values = _values(field, value_json, why_text)
        async with study_reads(context.app_state, context.workspace_id) as db:
            workspace, design = await _load(db, design_id)
            await _may_change(db, workspace, design)
            after = decision.changed(design, values)
            result = await decision.compare(db, workspace, design, after)
            result.data["base_seq"] = design.revision
            return result

    async def _decision_waits(arguments) -> bool:
        """Whether a decision waits for the researcher. One that cannot be read runs at once and
        the tool refuses it."""
        try:
            values = _values(arguments.get("field"), str(arguments.get("value_json")), "read")
            async with study_reads(context.app_state, context.workspace_id) as db:
                _, design = await _load(db, str(arguments.get("design_id")))
            return decision.asks_another(design, decision.changed(design, values))
        except Refused:
            return False

    @tool(
        reads_outcome=False, changes_data=False, decision=True,
        title="Set one part of the plan", preview=_preview, waits=_decision_waits,
    )  # fmt: skip
    async def design_decide(
        design_id: str, field: Suggestible, value_json: str, why_text: str, refs: list[str]
    ) -> Result:
        """Set a design field, with the reason. It is recorded as your choice and the researcher
        reads it in the plan they lock. A value that makes the plan answer another question than
        the one they chose (its outcome, groups, population, level or size) waits for them, with
        its impact shown. ``value_json`` is the value alone, as JSON: level "exploration" or
        "confirmation"; horizon a whole number, target a number, neither in quotes; arms and
        features ["..."]; full_against_baseline true or false; missing_mechanism "mcar", "mar" or
        "mnar"; variables [{"column", "before": "yes"|"no"|"unknown", "changed_by_exposure":
        "yes"|"no"|"maybe"|"unknown"}]; groups {"a": [{"column", "op": "==", "value"}], "b": [...],
        "a_label", "b_label"}; assignment text: how each row came to be in its group, in the
        researcher's words. A value that does not fit is answered with the shape it takes.

        ``variables`` is where the main comparison is adjusted: every column with before "yes"
        and changed_by_exposure "no" is held equal in the number the rule reads
        (``main_analysis`` of design_read says it back); any other answer leaves the column out.
        A column measured at about the time the groups were set, which they could hardly have
        moved, is before "yes" with that doubt written as a limitation.

        ``intercurrent`` holds only what happens to a case after the start and changes what its
        outcome means (a patient moved before the end), with how it is handled. A missing or
        impossible value, a doubt about the source, the interval used and how the result is
        reported are none of these and wait for nobody: write them in the answer to the review's
        note, a rival's check or the statement.

        ``rival_checks`` is where the plan earns its worth: a result
        that no other explanation was tried against convinces nobody. Give the whole list:
        [{"rival": its id or words, "kind": "adjust_for" with "column",
        "restrict" with "filter", "negative_control_outcome" with "column", or "model" with
        "arm"}]. Give one for each rival a column of these data can speak to (a mix of ages:
        adjust for age), and add an explanation of your own when you see one. Execution carries
        them out after the lock: read them in ``checks_beside_it``, not in the matrix."""
        values = _values(field, value_json, why_text)
        async with study_writes(context.app_state, context.workspace_id) as db:
            workspace, design = await _load(db, design_id, for_update=True)
            await _may_change(db, workspace, design)
            card = await decision.approval(db, context)
            if card is not None and (card.get("preview") or {}).get("base_seq") != design.revision:
                raise Refused("The design changed since the impact preview. Propose it again.")
            after = decision.changed(design, values)
            by = await decision.approver(db, context, design, after)
            impact = await decision.compare(db, workspace, design, after)
            row = await append_record(
                db, context.workspace_id, kind=DECIDED,
                payload={
                    "decisions": after.decisions.model_dump(mode="json"),
                    "accepted": list(dict.fromkeys([*design.accepted, field]))
                    if by else design.accepted,
                    "summary": ("You approved: " if by else "The assistant decided: ")
                    + field_label(field),
                    "field": field, "value": values[field], "why": why_text.strip()[:2000],
                    "refs": list(dict.fromkeys(refs)), "set_by": "agent",
                    "approved_by": by,
                },
                actor_kind="agent", actor_user_id=context.user_id, actor_label=actor.label,
                object_id=design_id, object_kind=service.KIND,
            )  # fmt: skip
        # the counts precision, balance and missing data are read from follow the decision at once
        async with study_writes(context.app_state, context.workspace_id) as db:
            workspace, design = await _load(db, design_id)
            await aggregates.ensure(context.app_state, db, workspace, design, actor)
        said = {"decided": field, "seq": row.seq}
        if added := impact.data["impact_preview"]["blocking_added"]:
            said["now_to_repair"] = [p["message"] for p in added]
        if field == "variables":
            said |= _adjustment(after.decisions)
        elif field in ("assignment", "rival_checks") and after.decisions.groups is not None:
            if "confounder" not in roles(after.decisions).values():
                said["held_equal"] = CRUDE
        return _result(said)

    @tool(
        reads_outcome=False, changes_data=False, decision=False,
        title="Draft what the study will conclude",
    )  # fmt: skip
    async def design_draft_statement(design_id: str, statement: str) -> Result:
        """Write the plan's one plain statement: what will be concluded, from which number and
        size, and when it stays open. The researcher reads it, may rewrite it, and confirms it
        by locking the plan. One they wrote themselves is kept."""
        text = statement.strip()[:8000]
        if not text:
            raise Refused("Write the sentence the researcher will read.")
        async with study_writes(context.app_state, context.workspace_id) as db:
            workspace, design = await _load(db, design_id, for_update=True)
            await _may_change(db, workspace, design)
            theirs = await db.scalar(
                select(StudyRecord.id).where(
                    StudyRecord.workspace_id == context.workspace_id,
                    StudyRecord.object_id == design_id,
                    StudyRecord.kind == "design.statement",
                    StudyRecord.actor_kind == "user",
                ).limit(1)
            )  # fmt: skip
            if theirs is not None:
                raise Refused("The researcher wrote this statement: suggest a change to them.")
            await append_record(
                db, context.workspace_id, kind="design.statement",
                payload={"summary": "Drafted what the study will conclude.", "statement": text},
                actor_kind="agent", actor_user_id=context.user_id, actor_label=actor.label,
                object_id=design_id, object_kind=service.KIND,
            )  # fmt: skip
        return _result({"statement": text})

    @tool(reads_outcome=False, changes_data=False, decision=False, title="Read the newer data")
    async def design_use_newer_data(design_id: str) -> Result:
        """Move the design to the version Data published in place of the one it reads, such as one
        with a column you asked for. Its decisions stay; the rows kept sealed must be the same.
        The dry run and the critique then read the new version. A plan
        not locked follows by itself when your turn ends: call this only to go on with the new
        version in this turn. A locked plan stays on the version it was locked on."""
        async with study_reads(context.app_state, context.workspace_id) as db:
            workspace, design = await _load(db, design_id)
            await _may_change(db, workspace, design)
            if design.status == service.LOCKED:
                raise Refused(
                    "This plan is locked: it stays on the version it was locked on. A plan on the "
                    "newer version is another plan: it starts when the researcher accepts a new "
                    "link from the Question."
                )
            if design.data.publication_id is None or not await facts.data_stale(db, design):
                raise Refused("This design already reads the newest published version.")
            try:
                data = await facts.newer_publication(
                    context.app_state, db, workspace.project_id, design
                )
            except APIError as error:
                raise Refused(error.message) from error
        before = {c.name for c in design.data.columns}
        now = {c.name for c in data.columns}
        async with study_writes(context.app_state, context.workspace_id) as db:
            workspace, design = await _load(db, design_id, for_update=True)
            await _may_change(db, workspace, design)
            await service.refreshed(db, workspace, design, data, context.user_id, "agent")
        async with study_writes(context.app_state, context.workspace_id) as db:
            workspace, design = await _load(db, design_id)
            await aggregates.ensure(context.app_state, db, workspace, design, actor)
            family = design.question.family.key if design.question.family else None
            behind = [
                d.object_id for d in await service.designs_of(db, context.workspace_id)
                if family and d.family_key == family
                and d.data.clean_version_id != data.clean_version_id
            ]  # fmt: skip
        return _result({
            "design": design_id, "columns_added": sorted(now - before),
            "columns_gone": sorted(before - now),
            **({"move_these_too": behind, "why": "a family is handed on from one version"}
               if behind else {}),
            "next": "Decide what the new columns change in the plan, then dry run it again.",
        })  # fmt: skip

    @tool(reads_outcome=False, changes_data=False, decision=False, title="Critique the protocol")
    async def design_critique(design_id: str) -> Result:
        """Ask the independent critic to review the current protocol."""
        from management.workspace.design.routes import _filled_or_refused, critique_design

        async with study_reads(context.app_state, context.workspace_id) as db:
            workspace, design = await _load(db, design_id)
            await _may_change(db, workspace, design)
            made = await _filled_or_refused(db, workspace.project_id, design)
        try:
            found = await critique_design(
                context.app_state, workspace, design, made, context.user_id
            )
        except APIError as error:
            raise Refused(error.message) from error
        if not found["independent"]:
            return _result({
                "critiqued": False, "why": found.get("reason") or "no independent model read it",
                "next": "No independent review was made. Tell the researcher why; the plan cannot "
                "be locked before one.",
            })  # fmt: skip
        return _result(
            {
                "critiqued": design_id,
                "next": "Read the current critique with design_read and answer every note with "
                "design_draft_answer, those the plan was changed for too: the next review reads "
                "the answers, and a note left with none is raised again.",
            }
        )

    @tool(
        reads_outcome=False, changes_data=False, decision=True,
        title="Declare a method written for this study", waits=lambda _arguments: False,
    )  # fmt: skip
    async def design_own_method(
        design_id: str,
        kind: Literal["model", "step", "estimator"],
        id: str,
        label: str,
        learns: bool,
        why_text: str,
        refs: list[str],
        code: str = "",
        columns: list[str] = [],  # noqa: B006 - never changed
        beside: bool = False,
    ) -> Result:
        """Write a method of your own: the menu is a default, never the limit. ``label``: its title
        for the researcher, in words, on every card and in the report ("Stones of the same size,
        matched in pairs"); ``id`` is only yours.

        A ``model`` or ``step`` (prediction, comparison of methods) is implemented in the run
        function. An ``estimator`` (comparison of groups, description) is ``code`` here:
        ``estimate(rows, y, group, adjust_for)`` returning (estimate, standard error, degrees of
        freedom or None). ``rows``: a DataFrame in file order with the columns to hold equal and
        ``columns``, whatever else it needs (a time, a unit); ``y``: the outcome as numbers;
        ``group``: 1 for the first group, 0 for the second, None in a description;
        ``adjust_for``: names to hold equal. numpy, pandas, scipy, statsmodels and scikit-learn
        are there: errors clustered by day, Newey-West, a block bootstrap, a mixed model,
        matching. The estimate stays the plan's difference of means or shares. The dry run says
        how often its interval errs where the answer is known, and the platform's own method runs
        beside it. ``beside``: another way to the same number, resting on other assumptions
        (matching or weighting beside a regression, another shape of a covariate, a test on
        a trimmed sample): write as many as teach something. In a comparison the dry run
        rehearses each (how often it errs,
        how wide its interval is) before the plan is locked, so choose the main one from that;
        Execution runs them all and says whether the conclusion rests on the choice. The same
        ``id`` again replaces it; an estimator with no code removes it."""
        try:
            method = OwnMethod(
                id=id, kind=kind, label=label, learns=learns, why=why_text.strip(),
                code=code if kind == "estimator" else None,
                columns=columns if kind == "estimator" else [],
                beside=beside and kind == "estimator",
            )  # fmt: skip
        except ValidationError as error:
            raise Refused(str(error.errors()[0]["msg"])) from error
        async with study_writes(context.app_state, context.workspace_id) as db:
            workspace, design = await _load(db, design_id, for_update=True)
            await _may_change(db, workspace, design)
            methods = list(design.decisions.own_methods) if design.decisions else []
            known = any(m.id == id for m in methods)
            removed = kind == "estimator" and not code.strip()
            if removed and not known:
                raise Refused(f"no method {id} is declared: an estimator is given with its code")
            # the same id is replaced; a new main estimator takes the main one's place, and the
            # ways beside it stay
            methods = [
                m
                for m in methods
                if m.id != id
                and (kind != "estimator" or m.kind != "estimator" or m.beside or beside or removed)
            ]
            made = [] if removed else [method]
            proposed = decision.changed(design, {"own_methods": [*methods, *made]})
            if problems := own.plan_problems(proposed.decisions, design.question.question_type):
                raise Refused(problems[0].message)
            await append_record(
                db, workspace.id, kind=DECIDED,
                payload={
                    "decisions": proposed.decisions.model_dump(mode="json"),
                    "accepted": design.accepted, "field": "own_methods",
                    "summary": f"{'Took out' if removed else 'Declared'} a method written for "
                    f"this study: {label}",
                    "set_by": "agent",
                    "why": method.why, "refs": list(dict.fromkeys(refs)),
                    "approved_by": await decision.approver(db, context, design, proposed),
                },
                actor_kind="agent", actor_user_id=context.user_id, actor_label=actor.label,
                object_id=design_id, object_kind=service.KIND,
            )  # fmt: skip
        return _result({"removed" if removed else "declared": f"own:{id}"})

    return [
        # the assistant of the whole family has the list in its instructions (``agent.drafted``)
        *([design_list] if context.design_id is not None else []),
        design_read,
        design_explain,
        *(
            [design_suggest]
            if context.design_id is not None
            else [
                design_decide,
                design_own_method,
                design_critique,
                design_draft_statement,
                design_use_newer_data,
                *compute.toolkit(context),
                *prepare.toolkit(context),
                *researcher.toolkit(
                    context,
                    _load,
                    _may_change,
                ),
            ]
        ),
        design_draft_answer,
        design_read_run_function,
        design_write_run_function,
        design_dry_run,
        design_dry_run_wait,
        *report.tools("design", overview, context, design_results.SECTIONS),
    ]


def _fits(design, field: str, value: Any) -> bool:
    try:
        decision.changed(design, {field: value})
    except Refused:
        return False
    return True


async def suggestions_of(db, workspace_id: UUID, design) -> list[dict[str, Any]]:
    """The assistant's proposals for a design, the latest per field. One the plan cannot take
    (kept before proposals were checked) is left out: accepting it could only fail."""
    from management.workspace.models import StudyRecord

    rows = await db.scalars(
        select(StudyRecord)
        .where(
            StudyRecord.workspace_id == workspace_id,
            StudyRecord.object_id == design.object_id,
            StudyRecord.kind == SUGGESTED,
        )
        .order_by(StudyRecord.seq)
    )
    latest: dict[str, dict[str, Any]] = {}
    for row in rows:
        if not _fits(design, row.payload["field"], row.payload["value"]):
            continue
        latest[row.payload["field"]] = {
            "field": row.payload["field"],
            "value": row.payload["value"],
            "why": row.payload.get("why"),
            "by": row.actor_label,
            "seq": row.seq,
        }
    return list(latest.values())
