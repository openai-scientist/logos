"""The teach-back sentence set against the plan it is given with.

The researcher owns the sentence they type when they approve the lock, so code never parses it.
One model call reads it against the plan (the exposure, the outcome and the adjustment set of each
hypothesis) and names each part where the sentence states something else; code checks only that
each difference quotes the sentence. The researcher sees the differences before the lock is
accepted and may keep the sentence as it is."""

from __future__ import annotations

import json
import logging
from typing import Any, Literal

from logos_engine.agent import Finish, run_call_blocking
from logos_engine.harness import Actor, Workspace
from pydantic import BaseModel

from logos_experiment_design.workbench import state
from logos_experiment_design.workbench.gap_words import say
from logos_experiment_design.workspace import hypotheses_of, mapping

logger = logging.getLogger(__name__)

#: The workspace object that holds the sentence the researcher was shown the differences of.
CHECK = "teach_back_check"
#: The gap the plan states when the sentence could not be set against it.
NOT_COMPARED = "teach_back_not_compared"

SYSTEM = """You compare one sentence a researcher typed about their study with the plan the study \
is locked with. The plan lists, for each hypothesis, its exposure, its outcome and the columns it \
adjusts for, and where given the outcome level the test models (outcome_event): a sentence that \
names that level, or that level against the outcome's other labels, names the plan's outcome. \
Name a difference only where the sentence states a different exposure, a different \
outcome or a different set of adjusted columns than every hypothesis of the plan holds (an empty \
list of adjusted columns is no adjustment, and a sentence that speaks of the plan's adjustment \
without naming columns states no different set): the part, \
the words of the sentence that state it (quote them exactly as typed, in the language typed) and \
what the plan holds for that part. A sentence that says nothing of a part differs in nothing on \
it. Never judge the sentence's wording, its strength or its limits."""


class _Difference(BaseModel):
    part: Literal["exposure", "outcome", "adjustment"]
    quote: str
    plan: str


class _Compared(BaseModel):
    differences: list[_Difference]


def _plan_of(ws: Workspace) -> list[dict[str, Any]]:
    programs = mapping(ws, "programs")
    out = []
    for h in hypotheses_of(ws):
        program = programs.get(h["id"]) or {}
        row = {
            "id": h["id"],
            "exposure": h.get("exposure") or [],
            "outcome": h.get("outcome") or [],
            "adjusts_for": program.get("covariates") or [],
        }
        # the level of the outcome the test models, so a sentence that names it ("Dropout") is
        # read as the plan's outcome and not as another one than the column ("Target")
        if program.get("event_level") is not None:
            row["outcome_event"] = program["event_level"]
        out.append(row)
    return out


def differences(ctx: Any, ws: Workspace, said: str) -> list[str] | None:
    """The lines that say where the sentence ``said`` states something other than the plan, each
    with the words of the sentence it rests on; empty when it matches; None when the call failed
    and nothing was compared."""
    task = json.dumps({"plan": _plan_of(ws), "sentence": said}, ensure_ascii=False)
    try:
        result = run_call_blocking(
            ctx,
            "teach_back",
            role="review",
            system=SYSTEM,
            task=task,
            finish=Finish(_Compared, lambda answer, trace: []),
            repairs=1,
        )
    except Exception:  # noqa: BLE001 - a sentence nobody could compare is kept, flagged
        logger.warning("the teach-back sentence could not be compared with the plan", exc_info=True)
        return None
    if result.output is None:
        return None
    own = " ".join(said.split()).casefold()
    return [
        f'{d.part}: you wrote "{d.quote.strip()}"; the plan holds {d.plan.strip()}'
        for d in result.output.differences
        if " ".join(d.quote.split()).casefold() in own and d.quote.strip()
    ]


def settle(ctx: Any, ws: Workspace, said: str) -> tuple[str | None, dict[str, Any]]:
    """What the lock does with the sentence ``said``: a refusal that shows the researcher what
    differs, asked once for each sentence, and the fields the plan keeps beside it. The same
    sentence approved again after the differences were shown is kept as theirs."""
    held = ws.get(CHECK)
    if held is not None and held["text"] == said:
        return None, {"differs": held["differs"], "kept_by_researcher": True}
    found = differences(ctx, ws, said)
    state.drop_gaps(ws, NOT_COMPARED)
    if found is None:
        # the sentence stays the researcher's, and the plan says nobody set it against the plan
        state.add_gap(ws, NOT_COMPARED, "lock", say("teach_back_not_compared"))
        return None, {"compared": False}
    if not found:
        return None, {"compared": True, "differs": []}
    ws.put(CHECK, {"text": said, "differs": found}, Actor.code)
    return (
        "nothing is locked: the researcher's sentence states something other than the plan "
        f"({'; '.join(found)}). Call lock_plan again: the question shows them what differs, and "
        "they keep the sentence by approving with it again or type another",
        {},
    )


def lines(ws: Workspace) -> list[str]:
    """The block of the lock question that shows what the last sentence stated other than the
    plan; empty when nothing was held back."""
    held = ws.get(CHECK)
    if held is None:
        unread = (ws.get("teach_back") or {}).get("compared") is False
        return [say("teach_back_not_compared")] if unread else []
    return [
        "Your sentence and the plan differ:",
        *[f"- {line}" for line in held["differs"]],
        "The plan is as listed above. To keep your sentence, approve with it again; or type "
        "another.",
    ]
