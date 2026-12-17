"""Provision drafts from the accepted Question inputs."""

import json

from logos_agent import Refused, Result, ToolSpec, tool
from logos_design import inputs
from logos_design.model import DataLimit
from pydantic import ValidationError

from management.core.errors import APIError
from management.workspace import links
from management.workspace.design import intake
from management.workspace.models import Workspace
from management.workspace.record import study_reads


def toolkit(context) -> list[ToolSpec]:
    @tool(
        reads_outcome=False, changes_data=False, decision=False, title="Read accepted Design inputs"
    )
    async def design_inputs() -> Result:
        """Read the accepted Question snapshots and their pinned Data evidence."""
        found = []
        async with study_reads(context.app_state, context.workspace_id) as db:
            workspace = await db.get(Workspace, context.workspace_id)
            for link in await links.links_of(db, context.study_id):
                if link["status"] != links.ACCEPTED or link["target"]["workspace_id"] != str(
                    context.workspace_id
                ):
                    continue
                _, snapshots = await intake.received(db, workspace, link["id"])
                found.extend(
                    {"link_id": link["id"], "sha256": pinned.document_sha256,
                     "document": pinned.document}
                    for pinned in snapshots
                )  # fmt: skip
        text = json.dumps(found, ensure_ascii=False, default=str)
        return Result({"inputs": text}, words=["inputs", text])

    @tool(
        reads_outcome=False, changes_data=False, decision=True,
        title="Create draft for {hypothesis_id}",
    )  # fmt: skip
    async def design_create(
        link_id: str,
        sha256: str,
        hypothesis_id: str,
        title: str,
        fields_json: str = "{}",
    ) -> Result:
        """Propose one draft from an accepted target, using researcher-supplied intake fields."""
        from management.workspace.design.routes import _create_from_input, _input_data

        if not title.strip() or len(title) > 120:
            raise Refused("Give the design a title of at most 120 characters.")
        try:
            fields = json.loads(fields_json)
            if not isinstance(fields, dict):
                raise Refused("fields_json must be an object.")
            async with study_reads(context.app_state, context.workspace_id) as db:
                workspace = await db.get(Workspace, context.workspace_id)
                approved = await intake.build_input(db, workspace, link_id, sha256, fields)
                doc = inputs.DesignInput.model_validate(approved.document)
                if doc.hypothesis(hypothesis_id) is None:
                    raise Refused("Choose a hypothesis that belongs to the approved snapshot.")
                if gaps := inputs.required_gaps(doc, hypothesis_id):
                    raise Refused("Input still needed: " + "; ".join(g.message for g in gaps))
                data = await _input_data(
                    context.app_state, db, workspace.project_id, context.user_id, doc
                )
            conditions = [
                DataLimit(id=f"handoff-condition-{i}", kind="handoff_condition", text=text)
                for i, text in enumerate(approved.provenance["conditions"], start=1)
            ]
            data = data.model_copy(update={"limitations": [*data.limitations, *conditions]})
            object_id = await _create_from_input(
                context.app_state, workspace, context.user_id, doc, hypothesis_id,
                title.strip(), data, approved=approved, agent=True,
            )  # fmt: skip
        except (APIError, ValidationError, json.JSONDecodeError) as error:
            raise Refused(error.message if isinstance(error, APIError) else str(error)) from error
        return Result({"created": object_id}, words=["created", object_id])

    return [design_inputs, design_create]
