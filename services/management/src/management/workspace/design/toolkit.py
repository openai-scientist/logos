"""The assistant's tools in a design Workspace.

The assistant reads a design and what blocks it, answers "why" from the standard and the Protocol,
writes the run function and runs the dry run within the standard's budget of fixes. It fills the
plan in itself, recorded as its choice, and only a value that changes the question waits for the
researcher (``decision.asks_another``). It never submits, approves or locks.
Each tool acts for the session's researcher, with that researcher's rights on the
design (the designer, the member the question is assigned to, or the Project Manager)."""

from __future__ import annotations

import asyncio
import json
from typing import Annotated, Any, Literal
from uuid import UUID

from logos_agent import Refused, Result, ToolSpec, tool
from logos_design import check as dry_check
from logos_design import critique as review
from logos_design import own
from logos_design.brief import label as field_label
from logos_design.decide import held, roles
from logos_design.explain import STEP_OF, why
from logos_design.model import OwnMethod
from logos_design.problems import DesignError
from logos_design.standard import load
from pydantic import BaseModel, Field, ValidationError
from sqlalchemy import select

from management.core.errors import APIError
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
from management.workspace.design.follow import follow
from management.workspace.models import StudyRecord, Workspace
from management.workspace.record import (
    Actor,
    study_reads,
    study_writes,
)

#: how often a call that waits for a rehearsal looks whether it ended
STEP_SECONDS = 2
#: a value the input document proposed: the researcher accepts it or not
SUGGESTED = "design.suggested"
#: What the assistant may set by itself.
SUGGESTIBLE = (
    "level",
    "known_before",
    "outcome",
    "primary_metric",
    "groups",
    "exposure",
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
    "missing_reason",
    "subgroups",
    # how the plan tells the rival explanations apart
    "rival_checks",
    "forks_off",
    # what the plan is checked against: the causal diagram, the published effects
    "diagram",
    "prior_evidence",
)
#: every part of the plan one call of ``design_decide`` may set
SETTABLE = (*SUGGESTIBLE, "sesoi", "statement")


class FieldValue(BaseModel):
    """One field of the plan, its value as JSON, and its own reason (else the call's)."""

    field: Annotated[str, Field(json_schema_extra={"enum": list(SETTABLE)})]
    value_json: str
    why_text: str = ""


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
    found = held(decisions)
    return {"held_equal": found, "left_out": [c for c in roles(decisions) if c not in found]}


#: how the platform's code compares two groups with columns held equal (``sandbox/harness.py``):
#: a live design asked Data twice, which cannot know
HELD_EQUAL_BY = (
    "A row with no outcome, or with an empty group column, is left out and counted. Where a column "
    "held equal has empty cells the plan's missing-data part says which of two ways is the main "
    "one, by how many rows are full: the full rows alone, or every row with the empty cells drawn "
    "many times; the other runs beside it. A number enters "
    "as a curve, or a straight line when the rows are few. The platform's code does all this: "
    "Data does not hold it."
)
#: said with the assignment and the rivals' checks while the main comparison holds nothing equal
CRUDE = (
    "The main comparison, the one the rule reads, holds no column equal. That is right where a "
    "draw made the groups. Where somebody chose who was in which, the crude difference mixes the "
    "effect with how the groups differed at the start: hold equal, with `variables`, the columns "
    "that say how each case looked when it was chosen. The crude comparison is then shown beside "
    "it, and a rival's check does not take its place: what is read first is the main number."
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

    async def _load(db, design_id: str, *, for_update: bool = False):
        """The design ``design_id`` names; with none given, the only one there is."""
        workspace = await db.get(Workspace, context.workspace_id)
        found = None
        if design_id:
            found = await service.design_of(
                db, context.workspace_id, design_id, for_update=for_update
            )
        if found is None:
            there = service.live(await service.designs_of(db, context.workspace_id))
            if design_id or len(there) != 1:
                named = "; ".join(f"{d.object_id} ({d.title}, {d.status})" for d in there)
                raise Refused(
                    (f"No design {design_id} in this Workspace. " if design_id else "")
                    + (f"Name one as design_id: {named}" if there
                       else "There is no draft yet: create one with design_create.")
                )  # fmt: skip
            found = await service.design_of(
                db, context.workspace_id, there[0].object_id, for_update=for_update
            )
        return workspace, found

    def _filled(design):
        try:
            return service.filled(design)
        except DesignError as error:
            raise Refused(error.message) from error

    async def _may_change(db, workspace, design) -> None:
        if design.status not in service.EDITABLE:
            raise Refused(f"the design is {design.status}: it waits for the Project Manager")
        role = await db.scalar(
            select(ProjectMembership.role_code).where(
                ProjectMembership.project_id == workspace.project_id,
                ProjectMembership.user_id == context.user_id,
                ProjectMembership.status == "active",
            )
        )
        if not await service.may_edit(db, workspace, design, role, context.user_id):
            raise Refused(
                "only the designer, the assigned member or the Project Manager changes it"
            )

    @tool(
        reads_outcome=True,  # its overview may relate the columns to the outcome
        changes_data=False,
        decision=False,
        title="Read the plan",
    )
    async def design_read(design_id: str = "", part: str = "") -> Result:
        """Read a plan as it stands: the question, the saved outcome, each decision and who set it,
        what the standard filled, what stops the lock, the rehearsal and the review.
        ``design_id`` may be left out while there is one plan, here and in every tool.

        ``part`` reads one thing instead: a field (primary_metric, validation.scheme,
        analysis.rule) for who set it, why, what was not allowed and what its step teaches, to
        answer the researcher from; ``run_function`` for the code of the run, the platform's own
        beside it; ``overview`` for what the whole design adds up to, to write its report from
        (its takeaways, and its analyses by key); ``overview:<key>`` for the rows of one."""
        name, _, analysis = part.partition(":")
        if name == "overview":
            return report.told(await overview(), analysis, design_results.SECTIONS)
        if part and part != "run_function" and not part.startswith(tuple(STEP_OF)):
            raise Refused(f"no part {part}: run_function, overview, or a field: "
                          f"{', '.join(sorted(STEP_OF))}")  # fmt: skip
        async with study_reads(context.app_state, context.workspace_id) as db:
            _, design = await _load(db, design_id)
        made = _filled(design)
        if part == "run_function":
            if made is None:
                raise Refused("the design has no decisions yet")
            code = {"source": service.run_source(design, made), "by": design.run_by}
            if design.run_source is not None:
                code["platform_source"] = service.platform_run(made)
            return _result(code)
        if part:
            return _result(why(None if made is None else made.protocol, part))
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
        found = review.points(p.critique) if p.critique else []
        asked = {x.index for x in found if x.weighty and not x.rechecked}
        blockers = [
            {"code": x.code, "field": x.field, "message": x.message}
            for x in made.problems
            if x.blocking
        ]
        return _result(
            {
                "status": design.status,
                "question": p.question.model_dump(mode="json"),
                "outcome": outcome,
                "decisions": p.decisions.model_dump(mode="json"),
                "level": p.level,
                "ceiling": p.ceiling.model_dump(mode="json"),
                "set_by": {c.field: c.set_by for c in p.choices},
                "statement": p.statement,
                "columns": [c.model_dump(mode="json") for c in data.columns],
                "data_state": facts.data_state(data),
                "matrix": [c.model_dump(mode="json") for c in p.matrix],
                # what the locked plan computes and compares with the rule, whatever a label says
                "main_analysis": {
                    "adjusted_for": list(p.adjust_for),
                    "estimator": p.estimator.model_dump(mode="json") if p.estimator else None,
                    **({"how": HELD_EQUAL_BY} if p.adjust_for and p.missing is not None else {}),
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
                    if i.id in asked
                ],
            }
        )

    def _change(design, answers) -> tuple[Any, dict[str, Any]] | None:
        """The open change of the question among ``answers``, with the card that asks for it."""
        given = [a if isinstance(a, AnswerItem) else AnswerItem.model_validate(a) for a in answers]
        mine = next((a for a in given if a.item_id == review.PROMISE), None)
        made = _filled(design) if mine is not None else None
        critique = None if made is None else made.protocol.critique
        items = critique.items if critique else []
        item = next((i for i in items if i.id == review.PROMISE), None)
        if item is None or item.resolution == "limit":
            return None
        return item, decision.card(design, design, mine.answer_text)

    async def _change_waits(arguments) -> bool:
        """A change of the question is put to the researcher on one card, once."""
        try:
            async with study_reads(context.app_state, context.workspace_id) as db:
                _, design = await _load(db, arguments.get("design_id") or "")
                asked = _change(design, arguments.get("answers") or [])
                return asked is not None and not await decision.declined(
                    db, context.workspace_id, asked[1]
                )
        except (Refused, ValidationError):
            return False

    async def _change_preview(answers: list[AnswerItem], design_id: str = "") -> Result:
        async with study_reads(context.app_state, context.workspace_id) as db:
            _, design = await _load(db, design_id)
        asked = _change(design, answers)
        if asked is None:
            raise Refused("The plan no longer changes the question: read the design again.")
        return Result({"card": asked[1]}, words=["card", *decision.card_words(asked[1])])

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=True,
        title="Answer the points of the review",
        waits=_change_waits,
        preview=_change_preview,
    )
    async def design_draft_answer(answers: list[AnswerItem], design_id: str = "") -> Result:
        """Answer the review's points, every one in one call. Only a point whose verdict is 'fix'
        and one that blocks ask for an answer; any other goes with the plan as a limitation.

        resolution 'fixed': what changed, at which step (change the plan first); 'answered': the
        evidence that the point does not hold here, or where the plan already covers it: the
        reviewer may be wrong; 'limit': the reason, only when nothing in the data and no code you
        could write settles it, with what you tried: it goes with the plan as the reviewer's
        opinion. One that blocks breaks a level one rule: it is fixed, never accepted as a limit.
        The reviewer reads the answers at the next design_critique, all at once. A change of the
        question itself (code:promise) is the researcher's: the call puts it to them on one card,
        with your answer as the reason."""
        if not answers:
            raise Refused("give at least one answer")
        drafted: list[str] = []
        refused: dict[str, str] = {}
        repairs: list[str] = []
        accepted = False
        async with study_writes(context.app_state, context.workspace_id) as db:
            workspace, design = await _load(db, design_id, for_update=True)
            await _may_change(db, workspace, design)
            change, card = _change(design, answers), await decision.approval(db, context)
            made = _filled(design)
            critique = None if made is None else made.protocol.critique
            items = {i.id: i for i in (critique.items if critique else [])}
            for answer in answers:
                item, text = items.get(answer.item_id), answer.answer_text.strip()
                limit, given = answer.resolution == "limit", answer.resolution
                if given == "answered" and item is not None and item.blocking:
                    given = "fixed"  # the reviewer reads where the plan does it
                    repairs.append(answer.item_id)
                if item is None:
                    why_not = f"no such point: one of {', '.join(items) or 'none yet'}"
                elif limit and item.blocking:
                    why_not = "this item blocks: it is fixed at its step, never accepted as a limit"
                else:
                    why_not = None
                if why_not is not None:
                    refused[answer.item_id] = why_not
                    continue
                if item.id == review.PROMISE:
                    shown = ((card or {}).get("preview") or {}).get("card") or {}
                    if change is None:
                        refused[item.id] = "the researcher already accepted this change"
                    elif shown.get("key") == change[1]["key"]:
                        await researcher.settle_change(
                            db, workspace, design, context.user_id, item, text
                        )
                        accepted = True
                    elif card is not None:
                        refused[item.id] = "the plan changed since they were asked: ask again"
                    else:
                        refused[item.id] = decision.declined_text(change[1])
                    continue
                await service.change(
                    db,
                    workspace,
                    design,
                    "design.critique_answered",
                    {
                        "summary": "The assistant answered a point of the review.",
                        "item_id": item.id,
                        "resolution": given,
                        "reason": text,
                        "text_sha256": review.text_hash(item.text),
                        "set_by": "agent",
                    },
                    actor,
                )
                drafted.append(item.id)
        if not drafted and not accepted:
            raise Refused("; ".join(f"{k}: {v}" for k, v in refused.items()))
        said: dict[str, Any] = {"answered": drafted} | service.new_version(design)
        if accepted:
            said["the_researcher_accepted"] = "the change of the question"
        if repairs:
            said["read_as_fixed"] = f"{', '.join(repairs)}: a point that blocks is settled only by"
            said["read_as_fixed"] += " the plan itself, so the reviewer reads where it does it"
        fixed = {a.item_id for a in answers if a.resolution != "limit"}
        unread = [items[i] for i in drafted if i in fixed and items[i].source == "critic"]
        if unread:
            said["next"] = (
                "once your changes are made, one design_critique has the reviewer read these "
                "answers; unread, a point that blocks holds the lock and any other goes with the "
                "plan as a limitation"
            )
        if refused:
            said["refused"] = refused
        return _result(said)

    # code is no question for the researcher: it is checked and rehearsed, and they read what the
    # plan does before it is locked
    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=True,
        title="Write the code of the run",
        waits=lambda _arguments: False,
    )
    async def design_write_run_function(source: str, why_text: str, design_id: str = "") -> Result:
        """Replace the run function of a draft. It defines build(config_id, seed) returning an
        UNFITTED estimator for each configuration of the matrix; every step that learns is a step
        of the estimator; it reads no file and computes no metric (the platform fits and scores).
        Start from the platform's function (design_read, part run_function); writing that text
        unchanged goes back to it."""
        found = dry_check.static(source)
        if found:
            raise Refused("; ".join(p.message for p in found))
        async with study_writes(context.app_state, context.workspace_id) as db:
            workspace, design = await _load(db, design_id, for_update=True)
            await _may_change(db, workspace, design)
            made = _filled(design)
            back = made is not None and source.strip() == service.platform_run(made).strip()
            await service.change(
                db,
                workspace,
                design,
                "design.run_function",
                {
                    "summary": "The run uses the platform's own code again."
                    if back
                    else "The assistant wrote the code of the run.",
                    "source": source,
                    "by": "platform" if back else "agent",
                    "why": why_text,
                },
                actor,
            )
        return _result(
            {"written": dry_check.sha256(source)[:12], "platform": "yes" if back else "no"}
            | service.new_version(design)
        )

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        title="Rehearse the plan on made-up results",
        current=True,
    )
    async def design_dry_run(design_id: str = "") -> Result:
        """Rehearse the plan as it stands and read how it ended (a few minutes): the run function
        on one split of the development rows with the outcome shuffled. It shows no result, only
        what fails, what leaks and how often the interval errs where the answer is known. For a
        prediction to be confirmed on sealed rows it also measures, on the real development
        outcome, how much the score varies, and keeps that spread alone. LOGOS rehearses a plan
        by itself once your turn ends or its work reaches this phase: a call joins the one under
        way, and a plan rehearsed already gives what it found. Only the lock needs one that
        passed."""
        design = await _rehearsed(design_id)
        made = _filled(design)
        if made is None:
            raise Refused("the design has no decisions yet")
        dry = made.protocol.dry_run
        if dry is None:
            if stops := run.impossible(made.problems):
                raise Refused("Nothing can run yet: " + " ".join(p.message for p in stops))
            if not dry_check.needs_dry_run(made.protocol):
                return _result({"status": "nothing to rehearse: an exploration of the table runs "
                                "no model"})  # fmt: skip
            return _result({"status": "still running: go on with what does not depend on it"})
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
                **({} if dry.status == "passed" else {
                    "next": "the same plan fails the same way: change the part that fails, or "
                    "take it out and say so. The review and the other phases do not wait for it."
                }),
            }
        )  # fmt: skip

    async def _rehearsed(design_id: str):
        """The design read on the newest data, once the rehearsal of its plan ended: the one under
        way, or one started now."""
        limit = 2 * int(load().execution["timeout_seconds"]) + 120
        async with study_reads(context.app_state, context.workspace_id) as db:
            workspace, design = await _load(db, design_id)
            await _may_change(db, workspace, design)
        await follow(context.app_state, context.workspace_id, context.user_id)
        try:
            going = await run.ensure(
                context.app_state, context.workspace_id, design.object_id, actor, again=True
            )
        except (APIError, DesignError) as error:
            raise Refused(error.message) from error
        for waited in range(0, limit if going else 1, STEP_SECONDS):
            if waited:
                await asyncio.sleep(STEP_SECONDS)
            async with study_reads(context.app_state, context.workspace_id) as db:
                _, design = await _load(db, design.object_id)
            if not run.running(design):
                break
        return design

    def _choices(design, arguments) -> tuple[dict[str, tuple[dict, str]], dict[str, str]]:
        """Each field the call sets, with the values it gives the decisions and its reason, and
        why each of the others cannot be set."""
        given = [
            x if isinstance(x, FieldValue) else FieldValue.model_validate(x)
            for x in arguments.get("fields") or []
        ]
        why_all = str(arguments.get("why_text") or "").strip()
        found: dict[str, tuple[dict, str]] = {}
        wrong: dict[str, str] = {}
        for x in given:
            why_one = x.why_text.strip() or why_all
            try:
                if x.field not in SETTABLE:
                    raise Refused("field is one of: " + ", ".join(SETTABLE))
                if not why_one and x.field != "statement":
                    raise Refused("give its reason (why_text)")
                value = json.loads(x.value_json)
                if x.field == "statement":
                    if not isinstance(value, str) or not value.strip():
                        raise Refused("it takes the sentence the researcher will read")
                    found[x.field] = ({}, value.strip())
                    continue
                values = {x.field: value}
                if x.field == "sesoi":
                    size = researcher.size(value, why_one)
                    if size is None and value is not None:
                        raise Refused("it takes a number above 0, or null when none is justified")
                    size = size or dict(researcher.NO_SIZE)
                    if value and design.decisions is not None and design.decisions.sesoi_basis:
                        size["sesoi_basis"] = design.decisions.sesoi_basis
                    values = size
                found[x.field] = (values, why_one)
            except json.JSONDecodeError:
                wrong[x.field] = "value_json is not JSON"
            except Refused as error:
                wrong[x.field] = str(error)
        if found:
            try:  # together: one may hold only with another of the same call
                _set(design, found)
            except Refused:
                kept: dict[str, tuple[dict, str]] = {}
                for name, choice in found.items():
                    try:
                        _set(design, {**kept, name: choice})
                        kept[name] = choice
                    except Refused as error:
                        wrong[name] = str(error)
                found = kept
        if not found:
            raise Refused("; ".join(f"{k}: {v}" for k, v in wrong.items())
                          or "Give the fields to set, each with its value.")  # fmt: skip
        return found, wrong

    def _set(design, choices):
        values = {k: v for given, _ in choices.values() for k, v in given.items()}
        return decision.changed(design, values) if values else design

    def _reasons(choices) -> str:
        return "; ".join(f"{field_label(f)}: {why}" for f, (_, why) in choices.items()
                         if f != "statement")  # fmt: skip

    async def _preview(fields, why_text="", refs=(), design_id="") -> Result:
        async with study_reads(context.app_state, context.workspace_id) as db:
            workspace, design = await _load(db, design_id)
            await _may_change(db, workspace, design)
            choices, _ = _choices(design, {"why_text": why_text, "fields": fields})
            after = _set(design, choices)
            result = decision.compare(design, after)
            made = decision.card(design, after, _reasons(choices))
            return Result(
                {**result.data, "base_seq": design.revision, "card": made},
                words=[*result.words, "card", *decision.card_words(made)],
            )

    async def _decision_waits(arguments) -> bool:
        """Whether a decision waits for the researcher. One that cannot be read runs at once and
        the tool refuses it."""
        try:
            async with study_reads(context.app_state, context.workspace_id) as db:
                _, design = await _load(db, arguments.get("design_id") or "")
                after = _set(design, _choices(design, arguments)[0])
                return decision.asks_another(design, after) and not await decision.declined(
                    db, context.workspace_id, decision.card(design, after, "")
                )
        except (Refused, ValidationError, DesignError):
            return False

    @tool(
        reads_outcome=False, changes_data=False, decision=True,
        title="Set one part of the plan", preview=_preview, waits=_decision_waits,
    )  # fmt: skip
    async def design_decide(
        fields: list[FieldValue],
        why_text: str = "",
        refs: list[str] = [],  # noqa: B006 - never changed
        design_id: str = "",
    ) -> Result:
        """Set any number of fields of the plan at once, each with its reason (the call's
        ``why_text`` serves those without one; ``refs`` the runs that bear it out). What fits is
        kept; the answer says what does not, and the shape it takes. It is recorded as your
        choice, for the researcher to read in the plan they lock. A value that makes the plan
        answer another question than the one they chose (its outcome, groups, population, level
        or size) waits for them, with its impact shown. ``value_json`` is the value alone, as JSON:

        - level "exploration" or "confirmation"; horizon a whole number, target a number, neither
          in quotes; arms, features ["..."]; full_against_baseline true or false
        - missing_mechanism "mcar", "mar" or "mnar", with missing_reason; known_before what was
          known of these data before the plan; forks_off [{"id", "reason"}], the platform's own
          checks beside it you leave out
        - groups {"a": [{"column", "op": "==", "value"}], "b": [...], "a_label", "b_label"};
          assignment: how each row came to be in its group, as the researcher tells it
        - exposure, for a relation with an amount in place of groups, {"column", "step",
          "words"}: the answer is the change in the outcome with ``step`` more of it, so give a
          step a person thinks in (10, "10 minutes of exercise") and the size that matters for
          that step; never cut an amount into two groups only to have a comparison
        - variables [{"column", "before": "yes"|"no"|"unknown", "changed_by_exposure":
          "yes"|"no"|"maybe"|"unknown", "changed_by_outcome": "yes"|"no"|"unknown"}]: held equal
          in the main number (``main_analysis`` of design_read says it back) unless the answers say
          it came after the groups were set, or that the group or the outcome changes it; one whose
          time you cannot tell is "unknown", not "no"
        - sesoi: the smallest difference that matters, above 0, in the outcome's own unit, its
          reason saying where it comes from; null only when no amount can be justified
        - statement: the plan's one plain sentence, what will be concluded, from which number and
          size, and when it stays open (one the researcher wrote is kept)
        - intercurrent: only what happens to a case after the start and changes what its outcome
          means (a patient moved before the end), with how it is handled
        - rival_checks, the whole list: [{"rival": its id or words, "kind": "adjust_for" with
          "column", "restrict" with "filter", "negative_control_outcome" with "column", or
          "model" with "arm"}]. A result no other explanation was tried against convinces nobody:
          one for each rival a column can speak to, and any explanation of your own. Execution
          carries them out after the lock (``checks_beside_it``)
        - diagram {"nodes": [{"name", "measured"}], "edges": [["cause", "effect"]]}, which the
          columns held equal are checked against; prior_evidence [{"source", "metric", "low",
          "high"}], the published effects the size is read beside"""
        async with study_writes(context.app_state, context.workspace_id) as db:
            workspace, design = await _load(db, design_id, for_update=True)
            await _may_change(db, workspace, design)
            choices, wrong = _choices(design, {"why_text": why_text, "fields": fields})
            card = await decision.approval(db, context)
            if card is not None and (card.get("preview") or {}).get("base_seq") != design.revision:
                raise Refused("The design changed since the impact preview. Propose it again.")
            after = _set(design, choices)
            by = await decision.approver(db, context, design, after)  # refused when declined
            words = choices.pop("statement", None)
            if words is not None and await _their_statement(db, design.object_id):
                wrong["statement"] = "the researcher wrote it: suggest a change to them"
                words = None
            if design.status == service.LOCKED and after.decisions == design.decisions:
                choices = {}  # the locked plan already says this
            if not choices and words is None:
                same = {"unchanged": "the plan already says this"}
                return _result(same | ({"not_set": wrong} if wrong else {}))
            impact = decision.compare(design, after)
            # the card shows what changes the question: they approved that, nothing beside it
            shown = {
                name for name in choices if by and name in decision.MEANING
                and decision.meant(after.decisions, name) != decision.meant(design.decisions, name)
            }  # fmt: skip
            accepted_fields, step = list(design.accepted), design
            for name, (values, why_one) in choices.items():
                step = decision.changed(step, values)
                theirs = by if name in shown else None
                if theirs:
                    accepted_fields = list(dict.fromkeys([*accepted_fields, name]))
                await service.change(
                    db, workspace, design, DECIDED,
                    {
                        "decisions": step.decisions.model_dump(mode="json"),
                        "accepted": accepted_fields,
                        "summary": ("You approved: " if theirs else "The assistant decided: ")
                        + field_label(name),
                        "field": name, "value": values[name], "why": why_one,
                        "refs": list(dict.fromkeys(refs)), "set_by": "agent",
                        "approved_by": theirs,
                    },
                    actor,
                )  # fmt: skip
            if words is not None:
                await service.change(
                    db, workspace, design, "design.statement",
                    {"summary": "Drafted what the study will conclude.", "statement": words[1]},
                    actor,
                )  # fmt: skip
            opened = service.new_version(design)
            had, accepted = held(design.decisions) if design.decisions else [], False
            if by:  # approved here or answered at the stop: one decision, not asked again
                accepted = await researcher.accept_change(
                    db, workspace, design.object_id, context.user_id, _reasons(choices),
                    shown,
                )  # fmt: skip
        # the counts precision, balance and missing data are read from follow the decision at once
        async with study_writes(context.app_state, context.workspace_id) as db:
            workspace, design = await _load(db, design.object_id)
            await aggregates.ensure(context.app_state, db, workspace, design, actor)
        decided = [*choices, *(["statement"] if words is not None else [])]
        said = {"decided": ", ".join(decided)} | opened
        if wrong:
            said["not_set"] = wrong
        if "sesoi" in choices and "sesoi" not in shown:
            said |= researcher.other_size(design)
        if added := impact.data["impact_preview"]["blocking_added"]:
            left = [p["message"] for p in added if not (accepted and p["field"] == review.PROMISE)]
            if left:
                said["now_to_repair"] = left
        if "variables" in choices:
            said |= _adjustment(after.decisions)
            if gone := [c for c in had if c not in said["held_equal"]]:
                said["no_longer_held_equal"] = gone
            counted = [a.get("held_levels") or {} for a in design.aggregates.values()]
            if many := aggregates.wide(
                {c: n for a in counted for c, n in a.items() if c in said["held_equal"]}
            ):
                said["many_values"] = many
        elif {"assignment", "rival_checks"} & set(choices) and after.decisions.exposed:
            if not held(after.decisions):
                said["held_equal"] = CRUDE
        return _result(said)

    async def _their_statement(db, design_id: str) -> bool:
        """Whether the researcher wrote the statement of the plan themselves."""
        return await db.scalar(
            select(StudyRecord.id).where(
                StudyRecord.workspace_id == context.workspace_id,
                StudyRecord.object_id == design_id,
                StudyRecord.kind == "design.statement",
                StudyRecord.actor_kind == "user",
            ).limit(1)
        ) is not None  # fmt: skip

    @tool(reads_outcome=False, changes_data=False, decision=False, title="Critique the protocol")
    async def design_critique(design_id: str = "") -> Result:
        """Ask the independent reviewer to read the plan: whole the first time; later only what
        changed in what makes the main number, with the points still open and the answers it has
        not read. The plan is rehearsed first when it was not: one whose rehearsal then fails comes
        back to you unread, and is read as it is when you ask again."""
        from management.workspace.design.routes import _filled_or_refused, critique_design

        async with study_reads(context.app_state, context.workspace_id) as db:
            _, before = await _load(db, design_id)
        tried = {d["seq"] for d in before.dry_runs}
        design = await _rehearsed(before.object_id)
        made = _filled_or_refused(design)
        dry = made.protocol.dry_run
        if (
            dry is not None
            and run.counted(dry.model_dump())
            and design.dry_runs[-1]["seq"] not in tried
        ):
            return _result({
                "critiqued": False, "rehearsal": dry.status,
                "failed": [f"{c.id}: {c.error}" for c in dry.configs if not c.ok]
                + [p.message for p in dry.problems],
                "next": "mend what failed, or take it out, then ask again. When it keeps failing, "
                "ask again as it is: the reviewer then reads the plan with this in it.",
            })  # fmt: skip
        async with study_reads(context.app_state, context.workspace_id) as db:
            workspace = await db.get(Workspace, context.workspace_id)
        try:
            found = await critique_design(
                context.app_state, workspace, design, made, context.user_id
            )
        except APIError as error:
            raise Refused(error.message) from error
        if not found["independent"]:
            return _result({
                "critiqued": False, "why": found.get("reason") or "no independent model read it",
                "next": "No independent review was made. Tell the researcher why. The plan can be "
                "locked: it carries this as a limitation. Ask again before the lock if the reason "
                "may have passed.",
            })  # fmt: skip
        if found.get("seq") is not None:
            return _result({
                "critiqued": design.object_id,
                "stands": "nothing that makes the main number changed since the reviewer "
                "read it, and no answer waits for it: no other review is needed",
            })  # fmt: skip
        return _result(
            {
                "critiqued": design.object_id,
                "points": found["items"],
                "checked": found.get("checks", {}),
                "next": "Make the changes the points ask for, answer those that ask for a fix in "
                "one call of design_draft_answer, then ask for this once more. A point left open "
                "goes with the plan as a limitation; only one that breaks a level one rule "
                "(`blocking`) holds the lock.",
            }
        )

    @tool(
        reads_outcome=False, changes_data=False, decision=True,
        title="Declare a method written for this study", waits=lambda _arguments: False,
    )  # fmt: skip
    async def design_own_method(
        kind: Literal["model", "step", "estimator"],
        id: str,
        label: str,
        learns: bool,
        why_text: str,
        refs: list[str],
        code: str = "",
        columns: list[str] = [],  # noqa: B006 - never changed
        beside: bool = False,
        remove: bool = False,
        design_id: str = "",
    ) -> Result:
        """Write a method of your own: the menu is a default, never the limit. ``label``: its title
        for the researcher, in words, on every card and in the report ("Stones of the same size,
        matched in pairs"); ``id`` is only yours.

        A ``model`` or ``step`` (prediction, comparison of methods) is implemented in the run
        function. An ``estimator`` (comparison of groups, description) is ``code`` here:
        ``estimate(rows, y, group, adjust_for)`` returning (estimate, standard error, degrees of
        freedom or None). ``rows``: a DataFrame in file order with the columns to hold equal and
        ``columns``, whatever else it needs (a time, a unit), only the rows with a known outcome
        and a group: it cannot count or fill missing outcomes; ``y``: the outcome as numbers;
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
        Execution runs them all and says whether the conclusion rests on the choice. A new
        estimator without ``beside`` takes the main one's place. The same ``id`` again replaces it
        (with no code it keeps its own); only ``remove`` takes it out. ``code``, ``columns`` and
        ``beside`` are an estimator's: a model or step ignores them."""
        try:
            method = OwnMethod(
                id=id, kind=kind, label=label, learns=learns, why=why_text.strip(),
                code=code if kind == "estimator" else None,
                columns=columns if kind == "estimator" else [],
                beside=beside and kind == "estimator",
            )  # fmt: skip
        except ValidationError as error:
            wrong = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in error.errors())
            raise Refused(wrong) from error
        async with study_writes(context.app_state, context.workspace_id) as db:
            workspace, design = await _load(db, design_id, for_update=True)
            await _may_change(db, workspace, design)
            methods = list(design.decisions.own_methods) if design.decisions else []
            had = next((m for m in methods if m.id == id), None)
            if remove and had is None:
                declared = ", ".join(m.id for m in methods) or "none"
                raise Refused(f"no method {id} is declared (declared: {declared})")
            if had is not None and kind == "estimator" and not code.strip():
                method = method.model_copy(update={
                    "code": had.code, "columns": columns or had.columns,
                    "beside": beside or had.beside,
                })  # fmt: skip
            # the same id is replaced; a new main estimator takes the main one's place, and the
            # ways beside it stay
            methods = [
                m
                for m in methods
                if m.id != id
                and (
                    kind != "estimator"
                    or m.kind != "estimator"
                    or m.beside
                    or method.beside
                    or remove
                )
            ]
            made = [] if remove else [method]
            proposed = decision.changed(design, {"own_methods": [*methods, *made]})
            if problems := own.plan_problems(proposed.decisions, design.question.question_type):
                raise Refused(problems[0].message)
            approved_by = await decision.approver(db, context, design, proposed)
            await service.change(
                db, workspace, design, DECIDED,
                {
                    "decisions": proposed.decisions.model_dump(mode="json"),
                    "accepted": design.accepted, "field": "own_methods",
                    "summary": f"{'Took out' if remove else 'Declared'} a method written for "
                    f"this study: {label}",
                    "set_by": "agent",
                    "why": method.why, "refs": list(dict.fromkeys(refs)),
                    "approved_by": approved_by,
                },
                actor,
            )  # fmt: skip
        return _result(
            {"removed" if remove else "declared": f"own:{id}"} | service.new_version(design)
        )

    return [
        design_read,
        design_decide,
        design_own_method,
        design_critique,
        *compute.toolkit(context),
        *prepare.toolkit(context),
        *researcher.toolkit(context, _load, _may_change),
        design_draft_answer,
        design_write_run_function,
        design_dry_run,
        report.writer("design", overview, context, design_results.SECTIONS),
    ]


async def suggestions_of(db, workspace_id: UUID, design_id: str) -> list[dict[str, Any]]:
    """What was proposed for a design, the latest per field."""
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
