"""choose_design and read_threat: the study's design among the Writing Bank's designs, and each
threat to validity the bank ties to that design, read against the plan before the lock.

The bank's frame of the run (``platform.writing_bank_frame/v1``) reaches this stage when the
researcher chose the venue before the design. Its designs say what each kind of study supports
and cannot support, and which threats to validity it carries, each with how it is checked. A
check counts only when it is in the locked plan: a sensitivity analysis thought of after the
results is a forking path. So the agent chooses the design that fits how the data were gathered,
with its reason, and reads each of its threats: whether it applies to this study, on what ground,
and which fork of the plan checks it. Code keeps a fork only when the plan holds it. A threat
that applies, or may, with no fork is a gap the lock question states; an entry the bank holds as
a draft is a suggestion of where to look, never a reason to block the lock.
"""

from __future__ import annotations

import re
from typing import Any, Literal

from logos_contract.actions import ActionGroup, ActionType
from logos_engine import Tool
from logos_engine.context import RunContext
from logos_engine.harness import Actor, HarnessTool, Workspace, current_workspace
from logos_engine.harness.tool_rules import accepted
from pydantic import BaseModel, Field

from logos_experiment_design.tools.common import refuse
from logos_experiment_design.workspace import hypotheses_of, mapping, put

CHOOSE_DESIGN = ActionType(
    name="experiment_design.choose_design", group=ActionGroup.object_drafting
)
READ_THREAT = ActionType(name="experiment_design.read_threat", group=ActionGroup.object_drafting)

#: What the prelude keeps of the bank's frame: the designs and the threats they carry.
BANK_DESIGN = "bank_design"
DESIGN_CHOICE = "design_choice"
THREAT_READINGS = "threat_readings"
#: What the study asks, from the run's case.
STUDY_QUESTION = "study_question"
#: Words of a question that asks how well something can be predicted.
PREDICTION_ASKED = re.compile(
    r"\b(?:predict\w*|how well|forecast\w*|early[- ]warning|at risk of)\b", re.I
)

#: What a design and a threat say that this stage reads.
DESIGN_FIELDS = (
    "id",
    "name",
    "assignment",
    "supports",
    "cannotSupport",
    "causalLicence",
    "threats",
    "standards",
    "status",
)
THREAT_FIELDS = ("id", "name", "type", "mechanism", "mitigation", "status", "verification")


def bank_design_of(frame: Any) -> dict[str, Any] | None:
    """The designs of a bank frame, and the threats their entries name, trimmed to what this
    stage reads; None without a frame or without designs."""
    if frame is None:
        return None
    designs = [
        {k: d.get(k) for k in DESIGN_FIELDS}
        for d in frame.collections.get("designs") or []
        if d.get("id")
    ]
    if not designs:
        return None
    named = {t for d in designs for t in d.get("threats") or []}
    threats = [
        {k: t.get(k) for k in THREAT_FIELDS}
        for t in frame.collections.get("threats") or []
        if t.get("id") in named
    ]
    return {"release": frame.bank_release, "designs": designs, "threats": threats}


def chosen_design(ws: Workspace) -> dict[str, Any] | None:
    """The design the agent chose, with the bank's entry of it; None before it chose one."""
    bank, choice = mapping(ws, BANK_DESIGN), mapping(ws, DESIGN_CHOICE)
    entry = next((d for d in bank.get("designs") or [] if d["id"] == choice.get("design")), None)
    return {**choice, "entry": entry} if entry else None


def design_threats(ws: Workspace) -> list[dict[str, Any]]:
    """The threats of the chosen design, as the bank words them."""
    chosen = chosen_design(ws)
    if chosen is None:
        return []
    named = chosen["entry"].get("threats") or []
    by_id = {t["id"]: t for t in mapping(ws, BANK_DESIGN).get("threats") or []}
    return [by_id[t] for t in named if t in by_id]


def plan_fork_names(ws: Workspace) -> set[str]:
    """Every fork of the plan, by any of its names, over the hypotheses it holds."""
    from logos_experiment_design.plan import robustness_forks  # noqa: PLC0415

    names: set[str] = set()
    for h in hypotheses_of(ws):
        for f in robustness_forks(ws, h["id"]):
            names |= {f["name"], *f.get("also", [])}
    return names


class DesignArgs(BaseModel):
    design: str = Field(description="The id of one design of bank_design.designs (rd.*).")
    reason: str = Field(
        min_length=10,
        description="Why this design fits how the data were gathered: who chose the rows, when "
        "each column was recorded, whether anyone assigned the exposure.",
    )


def _choose(ctx: RunContext, args: DesignArgs) -> dict[str, Any]:
    ws = current_workspace()
    designs = {d["id"]: d for d in mapping(ws, BANK_DESIGN).get("designs") or []}
    if not designs:
        return refuse("this run has no bank frame, so there is no design to choose among")
    if args.design not in designs:
        return refuse(f"{args.design} is not one of the bank's designs: {sorted(designs)}")
    put(ws, DESIGN_CHOICE, {"design": args.design, "reason": args.reason}, Actor.agent)
    entry = designs[args.design]
    return accepted(
        design=args.design,
        supports=entry.get("supports"),
        cannot_support=entry.get("cannotSupport"),
        threats=entry.get("threats"),
        note="read each threat of the design with read_threat; plan a fork for each that applies",
    )


class ThreatArgs(BaseModel):
    threat: str = Field(description="The id of one threat of the chosen design (vt.*).")
    applies: Literal["yes", "no", "unclear"] = Field(
        description="Whether the threat applies to this study: 'yes' when the data or the plan "
        "show the conditions its mechanism needs, 'no' when they rule them out (saying nothing "
        "of them does not), 'unclear' when they do not say. It is a question about the study, "
        "not about the plan: a threat a fork checks still applies, so answer 'yes' and name the "
        "fork."
    )
    ground: str = Field(
        min_length=5,
        description="What of the data or the plan the answer rests on: a column, when it was "
        "recorded, how the rows were chosen.",
    )
    fork: str = Field(
        "",
        description="The name of the fork of the plan that checks the threat (plan it first with "
        "set_fork, following the threat's mitigation); empty when none does.",
    )


def _read(ctx: RunContext, args: ThreatArgs) -> dict[str, Any]:
    ws = current_workspace()
    threats = {t["id"]: t for t in design_threats(ws)}
    if not threats:
        return refuse("choose the study's design with choose_design first")
    if args.threat not in threats:
        return refuse(f"{args.threat} is not a threat of the chosen design: {sorted(threats)}")
    if args.fork and args.fork not in plan_fork_names(ws):
        return refuse(
            f"the plan holds no fork {args.fork}: plan it with set_fork, as the threat's "
            "mitigation says, then read the threat again"
        )
    readings = mapping(ws, THREAT_READINGS)
    readings[args.threat] = {
        "applies": args.applies,
        "ground": args.ground,
        "fork": args.fork or None,
    }
    put(ws, THREAT_READINGS, readings, Actor.agent)
    threat = threats[args.threat]
    return accepted(
        threat=args.threat,
        applies=args.applies,
        fork=args.fork or None,
        note=(
            "a threat that applies, or may, with no fork stays a gap the lock question states: "
            f"its check is {threat.get('mitigation')}"
            if args.applies != "no" and not args.fork
            else "recorded with the plan"
        ),
    )


def threat_gaps(ws: Workspace) -> list[str]:
    """What the plan still owes the bank's design: a design chosen, each of its threats read,
    and a fork for each threat that applies or may. Gaps, never a block of the lock."""
    if not mapping(ws, BANK_DESIGN).get("designs"):
        return []
    if chosen_design(ws) is None:
        return ["the study's design is not chosen among the bank's designs (choose_design)"]
    readings = mapping(ws, THREAT_READINGS)
    out = []
    for t in design_threats(ws):
        got = readings.get(t["id"])
        if got is None:
            out.append(f"the threat '{t['name']}' of the design is not read against the plan")
        elif got["applies"] != "no" and not got.get("fork"):
            may = "may apply" if got["applies"] == "unclear" else "applies"
            out.append(
                f"the threat '{t['name']}' {may} ({got['ground']}) and the plan has no check of "
                f"it; {t.get('mitigation')}"
            )
    return out


def bank_design_tools() -> list[HarnessTool]:
    return [
        HarnessTool(
            Tool(
                "choose_design",
                "Choose the study's design among the bank's designs (bank_design.designs): the "
                "one that fits how the data were gathered, with your reason. Its threats to "
                "validity are what the plan must check.",
                DesignArgs,
                _choose,
                mutates=True,
            ),
            CHOOSE_DESIGN.name,
        ),
        HarnessTool(
            Tool(
                "read_threat",
                "Read one threat to validity of the chosen design against this study: whether it "
                "applies, on what ground, and the fork of the plan that checks it. Plan the fork "
                "first with set_fork, as the threat's mitigation says; a threat that applies with "
                "no fork stays a gap the lock question states.",
                ThreatArgs,
                _read,
                mutates=True,
            ),
            READ_THREAT.name,
        ),
    ]


def question_gaps(ws: Workspace) -> list[str]:
    """Where the plan answers another question than the one asked: a question that asks how well
    the outcome can be predicted, with no hypothesis whose claim is a prediction. A gap the lock
    question states, with what would answer the question, never a block."""
    asked = (mapping(ws, STUDY_QUESTION).get("text") or "").strip()
    if not asked or not PREDICTION_ASKED.search(asked):
        return []
    if any(h.get("claim_type") == "prediction" for h in hypotheses_of(ws)):
        return []
    return [
        f"the question asks how well the outcome can be predicted (\u201c{asked}\u201d), and no "
        "hypothesis of the plan claims a prediction: add one whose analysis measures it (a model "
        "on what is known at the decision against one with the added record, judged by how well "
        "it ranks and how calibrated it is), or say which part of the question the plan answers"
    ]
