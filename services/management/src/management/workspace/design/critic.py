"""The independent critic of a design: what it reads and what it looks for. When it reads, how that
ends and how its points are answered is ``review``'s, one for all Workspaces.

The critic reads the Protocol: not the assistant's reasoning, not the researcher's conversation. It
reads it whole once; after that only when what makes the main number changed
(``logos_design.reviewed``) or an answer waits for it, with the difference made by code and the
points still standing. It checks the design against REFORMS modules 5 to 7, the items of a
statistical analysis plan, the leakage checklist L1 to L3 and each deviation from the standard. It
changes nothing. A point stops the plan only when it names a rule of level 1 (the rules code
enforces and no deviation may change) that code's own check of the Protocol finds broken
(``logos_design.critique.fails``): the critic finds what to look at, code decides what stops. A
number the Protocol does not hold is flagged, not trusted.

With no critic model, or the assistant's own, nothing runs and the design carries "not reviewed
independently", as the data stage's verification does. The run is traced in the design
Workspace's record and booked like any turn."""

from __future__ import annotations

import hashlib
import json
import re
from contextlib import suppress
from typing import Any
from uuid import UUID, uuid4

from logos_agent import OpenDisclosure, Refused, Role, Runtime
from logos_data.review import AGAIN, NOTING, SETTLED, Point
from logos_dataset.numbers import known, unknown
from logos_design import own
from logos_design.critique import LEVEL_ONE, code_saw, points
from logos_design.decide import HELD_EQUAL
from logos_design.model import Protocol
from logos_design.problems import DesignError

from management.core.errors import APIError
from management.workspace import review as reviews
from management.workspace import settled
from management.workspace.configuration import Critic, critic_of
from management.workspace.design import guidance, service
from management.workspace.models import Workspace
from management.workspace.record import study_reads
from management.workspace.turns import (
    StudyRecordPort,
    WorkspaceContext,
    budget_of,
)

BY_THE_PLATFORM = (
    "The researcher and the assistant write only `decisions`, `statement`, the reasons in "
    "`deviations` and the `why` of a choice they set. Every other text, name and table is written "
    "by the platform from those: nobody here can reword it. Wording that would mislead a reader "
    "is minor; when what the plan would do is wrong, name the decision that mends it. "
)

#: the reporting standards a point may cite beside the parts of the Protocol
STANDARDS = ("REFORMS", "SAP")

INSTRUCTIONS = (
    "You are the independent critic of an experiment design for quantitative research on "
    "tabular data, on another model than the assistant who helped design it. You read only the "
    "Protocol below. Check it against: REFORMS modules 5 to 7 (models, baseline, validation and "
    "leakage, metrics and uncertainty), the items of a statistical analysis plan (estimand, "
    "decision rule with the smallest difference that matters, multiplicity, sensitivity "
    "analyses, missing data, sample size and precision), the leakage checklist (L1.1 to L3.3) "
    "read in the dry run, and each deviation from the standard with its reason. Start with what "
    "could change the answer most, and look for an explanation of the expected result the plan "
    f"cannot tell apart. {NOTING} evidence: the source first when there is one ('REFORMS 5c', "
    "'SAP 12', 'L2'), then the parts of the Protocol by their names ('decisions.outcome'). In "
    "text, say the one change that mends it. Give rule only when it breaks one of these: "
    + "; ".join(f"{k}: {v}" for k, v in LEVEL_ONE.items())
    + f". In a comparison of groups nobody drew: {HELD_EQUAL} "
    + BY_THE_PLATFORM
    + "Write no number the Protocol does not hold. Do not restate what passes. When you have "
    "noted every problem, answer with one short sentence. "
)
#: said when the plan is read again
CHANGED = (
    f"You read this plan before. {AGAIN} `changed` gives each part of what makes the main number "
    "as it was and as it is: read it against the whole Protocol. Does the change let a column "
    "leak, answer another question, or bend the main number? Anything that breaks a rule named "
    "above is new, whether or not it changed. "
)


def protocol_text(protocol: Protocol) -> str:
    """What the critic reads: the Protocol, without any earlier critique."""
    body = protocol.model_dump(mode="json", exclude={"critique"})
    if (written := own.estimator(protocol.decisions)) and body.get("execution"):
        # a live review asked three times which of the two gives the main number
        body["execution"]["run_returns"] = (
            f"the number of the estimator written for this study ({written.id}), which the "
            "platform runs as the main analysis, with its own method beside it"
        )
    outcome = protocol.decisions.outcome or protocol.data.outcome
    for column in body["data"]["columns"]:
        if column["name"] == outcome:  # said once, as the analysis reads it (`outcome_kind`)
            column.pop("kind", None)
    return "Protocol:\n" + json.dumps(body, ensure_ascii=False, indent=1)


async def _critic(app_state, workspace_id: UUID) -> Critic:
    """The critic, or none when its model cannot be used: the review then says so."""
    try:
        return await critic_of(app_state, workspace_id)
    except APIError:
        return Critic(why="missing")


def _accept(protocol: Protocol, held: list[float], notes: list[dict[str, Any]]):
    """What makes a point of the reviewer one of the design's: ids no other reading of the plan
    gives, its sources checked, and code's own word beside a doubt on a rule."""
    parts = {*Protocol.model_fields, *STANDARDS, *LEVEL_ONE, "changed", "settled", "standing"}
    parts |= {x.code for x in (protocol.dry_run.leakage if protocol.dry_run else [])}
    prefix, shown = uuid4().hex[:12], protocol_text(protocol)

    def accept(point: dict[str, Any]) -> dict[str, Any]:
        rule, text = point["rule"] or "", point["text"]
        if rule and rule not in LEVEL_ONE:
            raise Refused("rule is one of: " + ", ".join(LEVEL_ONE) + "; or left out")
        cited = point["evidence"]
        # a name it was shown, at any depth: rivals[0].testable is of rivals, T3 is a row's id
        first = {e: re.split(r"[\s.,\[]", e)[0] for e in cited}
        if wrong := [e for e, name in first.items()
                     if not {e, name} & parts and f'"{name}"' not in shown]:  # fmt: skip
            raise Refused(
                f"no part of the Protocol is named {', '.join(wrong)}: cite one of "
                f"{', '.join(sorted(parts))}"
            )
        unsourced = list(dict.fromkeys(unknown(f"{text} {point['harm']}", held)))
        saw = code_saw(protocol, rule) if rule else ""
        return {
            "id": f"critic:{prefix}:{len(notes) + 1}", "source": "critic",
            "ref": ", ".join(cited)[:80], "where": point["where"], "harm": point["harm"],
            "text": text
            + (f" (numbers not in the Protocol: {', '.join(unsourced)})" if unsourced else "")
            + (f" (Code's own check: {saw}.)" if saw else ""),
            "verdict": "fix" if point["important"] or rule else "limit", "rule": rule,
        }  # fmt: skip

    return accept


async def read(
    app_state, workspace: Workspace, design_id: str, protocol: Protocol, user_id: UUID,
    standing: list[Point], change: list[dict[str, Any]] | None,
) -> dict[str, Any]:  # fmt: skip
    """Have the critic read the Protocol: whole, or, with ``change`` (each part of the main number
    as it was and as it is, empty when none did), again beside the points ``standing``. Returns the
    new ``items``, its word on each point (``checks``), whether it was independent and the model."""
    reviewer = await _critic(app_state, workspace.id)
    name = reviewer.name
    text = protocol_text(protocol)
    what = {
        "model": name,
        "read": {
            "what": "the Protocol alone: not the assistant's reasoning, not the conversation",
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "characters": len(text),
        },
    }
    if reviewer.why is not None:
        return {**what, "state": "not_independent", "items": [], "checks": {},
                "independent": False, "reason": reviewer.why}  # fmt: skip
    context = WorkspaceContext(
        app_state=app_state,
        workspace_id=workspace.id,
        study_id=workspace.project_id,
        kind="design",
        user_id=user_id,
        role=str(Role.CRITIC),
        model=name or "none",
        design_id=design_id,
    )
    async with study_reads(app_state, workspace.id) as db:
        before = {"settled": await settled.points(db, workspace)}
    if change is not None:
        before |= {
            "standing": [p.row() for p in standing],
            "changed": change or "no part of the main number, or no copy was kept: read it whole",
        }
    notes: list[dict[str, Any]] = []
    checks: dict[str, dict[str, Any]] = {}
    reviewed = await guidance.for_review(
        context, workspace, "critic",
        INSTRUCTIONS + SETTLED + (f" {CHANGED}" if change is not None else ""),
    )  # fmt: skip
    held = known(f"{json.dumps(change)}\n{text}")
    runtime = Runtime(
        model=reviewer.model,
        tools=reviews.reviewer_tools(notes, checks, standing, _accept(protocol, held, notes)),
        instructions=reviewed.instructions,
        record=StudyRecordPort(context),
        budget=budget_of(context),
        disclosure=OpenDisclosure(),
        role=Role.CRITIC,
        blind=True,
        name="design-critic",
        model_settings=reviewer.settings,
    )
    # the design's id opens the text, so the screen finds this design's critic among the turns
    told = json.dumps(before, ensure_ascii=False, indent=1)
    status, said = await reviews.ran(
        runtime, f"[design {design_id}]\n{told}\n\n{text}", reviewed.turn_id
    )
    if status != "done":  # cut short, it is not a review that found nothing
        raise APIError(503, "CRITIC_UNAVAILABLE", f"the critic ended {status}")
    return {
        **what,
        "state": "done",
        "items": notes,
        "checks": checks,
        "independent": True,
        "text": said,
        "design_id": design_id,
        "skills": {"critic": reviewed.skills},
    }


async def report(db, workspace: Workspace) -> dict[str, Any] | None:
    """The reviews of the Workspace's plans as they stand (``kinds.ReviewOf``)."""
    found = []
    for design in service.live(await service.designs_of(db, workspace.id)):
        with suppress(DesignError):  # a draft whose input no longer holds has no plan to read
            if design.critic and (made := service.filled(design)) is not None:
                found.append((design.object_id, made.protocol.critique))
    if not found:
        return None
    by = [(on, p) for on, c in found for p in points(c) if str(p.id).startswith("critic:")]
    return {
        "state": "done" if all(c.independent for _, c in found) else "not_independent",
        "points": [p for _, p in by],
        "detail": {p.id: {"on": on} for on, p in by},
    }
