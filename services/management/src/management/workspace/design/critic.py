"""The independent critic of a design: what it reads and what it looks for. When it reads, how that
ends and how its points are answered is ``review``'s, one for all Workspaces.

The critic reads the Protocol, its question in it, and what the lock rests on (``rests_on``): what
the researcher said, the counts of the groups and how the data was cleaned; not the assistant's
reasoning. It reads the plan whole once; after that only when what makes the main number changed
(``logos_design.reviewed``), with the difference made by code and the points still standing. It
checks the design against REFORMS modules 5 to 7, the items of a statistical analysis plan, the
leakage of a prediction and each deviation from the standard. It changes nothing. A point stops
the plan only when it names a rule of level 1 (the rules code enforces and no deviation may change)
that code's own check of the Protocol finds broken (``logos_design.critique.fails``): the critic
finds what to look at, code decides what stops. A number the Protocol does not hold is flagged, not
trusted.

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
from logos_data.statements import Statement
from logos_dataset.numbers import known, unknown
from logos_design import own
from logos_design.critique import LEVEL_ONE, code_saw, points
from logos_design.decide import HELD_EQUAL
from logos_design.model import Protocol
from logos_design.problems import DesignError

from management.core.errors import APIError
from management.datasets.personal_columns import shown
from management.workspace import review as reviews
from management.workspace import settled, statements
from management.workspace.configuration import critic_of
from management.workspace.data import store
from management.workspace.data.lifecycle import latest_revision, revision_at
from management.workspace.design import guidance, service
from management.workspace.design.aggregates import key_of
from management.workspace.exposure import OPEN, personal_now, scope_of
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
    "tabular data, on another model than the assistant who helped design it. You read the "
    "Protocol below, with the question it answers, and what it rests on: `person_said` (the "
    "researcher's own words), `known` (what stands as known of the study, and on whose word), "
    "`groups` (counted by code: their sizes and how alike they are), `outcome` (its values on the "
    "exploration rows, all groups together: could a few of them, or wrong ones, make the main "
    "number?) and `cleaning` (the steps the data went through); what the data's own level keeps "
    "from you is left out. Say where the plan goes against these. Weigh what the main comparison "
    "leaves out as well as what it holds equal, and for each say which way it would bend the main "
    "number. "
    "Check it against: REFORMS modules 5 to 7 (models, baseline, validation and leakage, "
    "metrics and uncertainty), the items of a statistical analysis plan (estimand, "
    "decision rule with the smallest difference that matters, multiplicity, sensitivity "
    "analyses, missing data, sample size and precision), for a prediction the leakage checks "
    "read in the dry run, and each deviation from the standard with its reason. Start with what "
    "could change the answer most, and look for an explanation of the expected result the plan "
    f"cannot tell apart. {NOTING} evidence: the source first when there is one ('REFORMS 5c', "
    "'SAP 12'), then the parts of the Protocol by their names ('decisions.outcome'). In "
    "text, say the one change that mends it. Give rule only when it breaks one of these: "
    + "; ".join(f"{k}: {v}" for k, v in LEVEL_ONE.items())
    + f". In a comparison of groups nobody drew: {HELD_EQUAL} "
    + BY_THE_PLATFORM
    + "Write no number the Protocol does not hold. Do not restate what passes. When you have "
    "noted every problem, answer with one short sentence. "
)
#: what the plan rests on beside its own text, as the critic may cite it
RESTS_ON = ("person_said", "known", "groups", "outcome", "cleaning")
#: what the critic reads of the groups: their rows and the other columns, never the outcome by group
COUNTED = (
    "rows_answered", "n", "n_a", "n_b", "units", "icc", "design_effect", "missing", "complete",
    "levels", "held_levels", "balance", "exposure_quarters",
)  # fmt: skip
#: said when the plan is read again
CHANGED = (
    f"You read this plan before. {AGAIN} `changed` gives each part of what makes the main number, "
    "and each check beside it, as it was and as it is: read it against the whole Protocol. Does "
    "the change let a column leak, answer another question, or bend the main number? Does a new "
    "check touch the rows or the assumption in doubt (`leaves_out`, `in_doubt`), and what stays "
    "open whatever it gives? Anything that breaks a rule named above is new, whether or not it "
    "changed. "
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
    if protocol.question_type == "compare_groups" and body.get("dry_run"):
        # an older rehearsal calls a column that tells the outcome a leak: here it is held equal
        checks = body["dry_run"]["leakage"]
        body["dry_run"]["leakage"] = [x for x in checks if x["code"] != "L2"]
    return "Protocol:\n" + json.dumps(body, ensure_ascii=False, indent=1)


def _said(one: Statement) -> dict[str, Any]:
    return {k: getattr(one, k) for k in ("subject", "aspect", "value", "status", "words")}


def _spread(counted: dict[str, Any], findings: list[dict[str, Any]], outcome) -> dict[str, Any]:
    """The values of the outcome on the exploration rows, all groups together: where they lie, and
    how many fall outside the range the Data Workspace gave it. Nobody else independent sees them
    before the lock."""
    ranges = [f for f in findings
              if f["check"] == "agent:valid_range" and f["columns"] == [outcome]]  # fmt: skip
    return {
        **{k: counted[k] for k in ("outcome_read_on", "share_rows", "sd") if k in counted},
        # one share for both groups, though it is kept once for each
        **({"share": counted["p_a"]} if "p_a" in counted else {}),
        **counted.get("outcome_spread", {}),
        **({"range": {k: ranges[-1]["statistics"].get(k) for k in ("low", "high")},
            "outside_range": ranges[-1]["counts"].get("n_outside")} if ranges else {}),
    }  # fmt: skip


async def rests_on(db, workspace: Workspace, design_id: str, protocol: Protocol) -> dict[str, Any]:
    """What the lock rests on beside the plan (``RESTS_ON``). A step of the cleaning comes without
    the assistant's reason for it, and none on a column kept from the models."""
    designs = await service.designs_of(db, workspace.id)
    held = next((d.aggregates for d in designs if d.object_id == design_id), {})
    counted = held.get(key_of(protocol) or "") or {}
    source = await db.get(Workspace, UUID(protocol.data.workspace_id))
    steps: list[dict[str, Any]] = []
    spread: dict[str, Any] = {}
    open_ = False
    if source is not None:
        number = protocol.data.published_revision
        revision = (await revision_at(db, source, number) if number is not None
                    else await latest_revision(db, source))  # fmt: skip
        hidden = (await personal_now(db, source)).withheld
        steps = shown(revision.steps if revision else [], hidden)
        outcome = protocol.decisions.outcome or protocol.data.outcome
        # counts and values of rows, as the data's own permission lets a model see them
        if not (open_ := await scope_of(db, source) == OPEN):
            counted = {}
        elif outcome not in hidden:
            found = (await store.facts_of(db, source))["findings"]
            spread = _spread(counted, found, outcome)
    return {
        "person_said": await settled.person_said(db, workspace, own=True),
        "known": [
            {**_said(x.now), **({"against": [_said(a) for a in x.against]} if x.against else {})}
            for x in (await statements.known(db, workspace.project_id)).values()
        ],
        "groups": {k: counted[k] for k in COUNTED if k in counted},
        "outcome": spread,
        "cleaning": [{k: s.get(k) for k in ("id", "kind", "columns", "state")}
                     | ({"params": s.get("params")} if open_ else {})
                     for s in steps if s.get("state") != "rejected"],
    }  # fmt: skip


def _accept(protocol: Protocol, told: str, held: list[float], notes: list[dict[str, Any]]):
    """What makes a point of the reviewer one of the design's: ids no other reading of the plan
    gives, its sources checked, and code's own word beside a doubt on a rule."""
    parts = {
        *Protocol.model_fields,
        *STANDARDS,
        *LEVEL_ONE,
        "changed",
        "settled",
        "standing",
        *RESTS_ON,
    }
    parts |= {x.code for x in (protocol.dry_run.leakage if protocol.dry_run else [])}
    prefix, seen = uuid4().hex[:12], f"{protocol_text(protocol)}\n{told}"

    def accept(point: dict[str, Any]) -> dict[str, Any]:
        rule, text = point["rule"] or "", point["text"]
        if rule and rule not in LEVEL_ONE:
            raise Refused("rule is one of: " + ", ".join(LEVEL_ONE) + "; or left out")
        # a name it was shown, at any depth: rivals[0].testable is of rivals, T3 is a row's id
        named = {e: re.split(r"[\s.,:\[]", re.sub(r"^Protocol[\s.]+", "", e))[0]
                 for e in point["evidence"]}  # fmt: skip
        # a doubt stands on what it cites that is there; one misnamed source does not lose it
        cited = [e for e, name in named.items() if {e, name} & parts or f'"{name}"' in seen]
        if not cited:
            raise Refused(
                f"no part of the Protocol is named {', '.join(named)}: cite one of "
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
    and each check beside it as it was and as it is, empty when no copy was kept), again beside the
    points ``standing``. Returns the new ``items``, its word on each point (``checks``), whether it
    was independent and the model."""
    reviewer = await critic_of(app_state, workspace.id)
    name = reviewer.name
    text = protocol_text(protocol)
    what = {
        "model": name,
        "read": {
            "what": "the Protocol, the researcher's words, what is known of the study, the "
            "counts of the groups, the spread of the outcome and the cleaning steps: not the "
            "assistant's reasoning",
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
        rests = await rests_on(db, workspace, design_id, protocol)
        before = {"settled": await settled.points(db, workspace), **rests}
    if change is not None:
        before |= {
            "standing": [p.row() for p in standing],
            "changed": change or "no copy of what you read was kept: read it whole",
        }
    notes: list[dict[str, Any]] = []
    checks: dict[str, dict[str, Any]] = {}
    reviewed = await guidance.for_review(
        context, workspace, "critic",
        INSTRUCTIONS + SETTLED + (f" {CHANGED}" if change is not None else ""),
    )  # fmt: skip
    facts = json.dumps(rests, ensure_ascii=False, default=str)
    held = known(f"{json.dumps(change)}\n{facts}\n{text}")
    runtime = Runtime(
        model=reviewer.model,
        tools=reviews.reviewer_tools(
            notes, checks, standing, _accept(protocol, facts, held, notes)
        ),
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
    told = json.dumps(before, ensure_ascii=False, indent=1, default=str)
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
