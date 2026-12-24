"""The agent proposes a lasting change of the Workspace's configuration, on a card: its reason from
the work, a choice of values each with what follows, and the researcher's own words. Only the
value the researcher chooses is published, as the next version of the Workspace's configuration,
under their name; the agent changes nothing by itself."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any, Literal

from logos_agent import Refused, Result, ToolSpec, answer_of, tool
from pydantic import BaseModel, Field

from management.audit.service import record_audit
from management.configuration import resolve, store
from management.configuration.catalogue import CATALOGUE, WORKSPACE, checked
from management.configuration.catalogue import Refused as NotTaken
from management.core.errors import APIError
from management.workspace.configuration_routes import Place
from management.workspace.configuration_routes import _check_models as check_models
from management.workspace.models import Workspace
from management.workspace.record import append_record, study_reads, study_writes

PROPOSED = "configuration.proposed"
#: When a value chosen now is first in force, by how its setting applies: the card says it
#: before the researcher chooses.
APPLIES = {
    "run": "from the next Run; the open Run keeps what it opened with",
    "design": "in designs made from now on; a design already made keeps its own",
    "now": "from the next step that reads it",
}
WHEN = {"run": "next_run", "design": "new_designs", "now": "next_step"}


class ProposedValue(BaseModel):
    """One value the researcher may choose."""

    label: str = Field(description="What the researcher reads on the option.")
    # a JSON type each model's tool schema accepts: a setting holds a count, a word or a list
    value: str | int | float | bool | list[str] | None = Field(
        description="The value, as the setting holds it; null gives the setting back to the "
        "project's choice."
    )
    consequence: str = Field(description="What this value changes in the work, and its cost.")
    recommended: bool


def _problem(workspace: Workspace, arguments: Mapping[str, Any]) -> str | None:
    """Why the proposal may not be put to the researcher, or None."""
    key = str(arguments.get("setting") or "")
    setting = CATALOGUE.get(key)
    if setting is None or not setting.means_something_in(workspace.kind):
        return f"{key} is not a setting of this Workspace"
    if WORKSPACE not in setting.scopes:
        return f"{key} is set by the {' or the '.join(setting.scopes)}, not in a Workspace"
    if arguments.get("applies") != WHEN[setting.applies]:
        return f"{key} applies {APPLIES[setting.applies]}: give applies={WHEN[setting.applies]}"
    if not str(arguments.get("evidence") or "").strip():
        return "name what in this work shows the change is needed"
    options = arguments.get("options") or []
    if len(options) < 2:
        return "offer at least two values, one of them the value in force"
    for option in options:
        value = option.get("value") if isinstance(option, Mapping) else None
        if value is None:
            continue
        try:
            checked(WORKSPACE, key, value)
        except NotTaken as error:
            return f"{option.get('label')}: {error.why}"
    return None


def toolkit(context) -> list[ToolSpec]:
    async def problem(arguments: Mapping[str, Any]) -> str | None:
        async with study_reads(context.app_state, context.workspace_id) as db:
            workspace = await db.get(Workspace, context.workspace_id)
            return _problem(workspace, arguments)

    @tool(
        reads_outcome=False,
        changes_data=False,
        decision=False,
        asks=problem,
        waits=lambda _arguments: True,
        words=["chosen", "setting", "applies", "response", "answer", "version"],
        title="Suggest a change of this Workspace's settings",
    )
    async def propose_setting(
        setting: str,
        reason: str,
        evidence: str,
        applies: Literal["next_run", "new_designs", "next_step"],
        options: list[ProposedValue],
    ) -> Result:
        """Propose that this Workspace change a setting of its configuration for the work to
        come, when this work shows the value in force does not fit the study: ``evidence`` names
        what showed it (a count against what the researcher expected, a result, a refusal), and
        ``reason`` why another value serves the study better. Offer the value in force and the
        values you would change it to, each with what it changes, and ``applies``: when a chosen
        value is first in force (the setting's own; a wrong one is refused with the right one).
        The change is this Workspace's, never the project's. Nothing changes unless the
        researcher chooses a value; their own words are an answer to act on, not a value."""
        given = answer_of()
        if given is None:
            async with study_reads(context.app_state, context.workspace_id) as db:
                workspace = await db.get(Workspace, context.workspace_id)
                given_now = {"setting": setting, "evidence": evidence, "applies": applies,
                             "options": [o.model_dump() for o in options]}  # fmt: skip
                raise Refused(_problem(workspace, given_now) or "the researcher gave no answer")
        response, text = given["response"], str(given.get("text") or "")
        applies = APPLIES[CATALOGUE[setting].applies]
        data: dict[str, Any] = {"setting": setting, "response": response, "applies": applies}
        async with study_writes(context.app_state, context.workspace_id) as db:
            workspace = await db.get(Workspace, context.workspace_id)
            if response == "choose":
                chosen = next(o for o in options if o.label == text)
                scope_id = str(workspace.id)
                head = await store.head(db, WORKSPACE, scope_id)
                set_ = {} if chosen.value is None else {setting: chosen.value}
                try:
                    async with db.begin_nested():  # a refused value leaves no version behind
                        row, changes = await resolve.publish(
                            db, WORKSPACE, scope_id, parent_version=head.version if head else 0,
                            set_=set_, unset=[] if set_ else [setting], user_id=context.user_id,
                        )  # fmt: skip
                        await check_models(db, Place(workspace.project_id, workspace), {setting})
                except NotTaken as error:
                    raise Refused(error.why) from error
                except APIError as error:
                    raise Refused(error.message) from error
                if changes:
                    record_audit(
                        db, actor_user_id=context.user_id, action="configuration.updated",
                        resource_type=f"{WORKSPACE}_configuration", resource_id=scope_id,
                        project_id=workspace.project_id, request_id=None,
                        details={"version": row.version if row else 0, "changes": changes,
                                 "proposed_by": f"{context.role}:{context.model}"},
                    )  # fmt: skip
                data |= {"chosen": chosen.label, "version": str(row.version if row else 0)}
                summary = (
                    f"{setting} changed to {json.dumps(chosen.value)}, {applies}."
                    if changes
                    else f"{setting} stays as it is: {json.dumps(chosen.value)}."
                )
            elif response == "answer":
                data["answer"] = text
                summary = f"{setting} stays; the researcher answered: {text}"
            else:
                data["answer"] = text
                summary = f"{setting} stays for now ({response})."
            await append_record(
                db, context.workspace_id, kind=PROPOSED,
                payload={"summary": summary, "reason": reason.strip(),
                         "evidence": evidence.strip(), **data},
                actor_kind="agent", actor_user_id=context.user_id,
                actor_label=f"{context.role}:{context.model}",
            )  # fmt: skip
        return Result(data, words=[text, summary, applies, str(data.get("version", ""))])

    return [propose_setting]
