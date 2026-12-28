"""Provision drafts from the accepted Question inputs."""

import json
from typing import Any

from logos_agent import Refused, Result, ToolSpec, tool
from logos_design import inputs
from logos_design.model import DataLimit
from pydantic import ValidationError

from management.core.errors import APIError
from management.workspace import links
from management.workspace.design import intake, service
from management.workspace.models import Workspace
from management.workspace.record import study_reads

#: what the snapshot records of how the question was reached, read by name: sent whole at every
#: phase it was 2.4 million characters in 15 minutes of a live run
APART = (
    "evidence.screening", "evidence.searches", "evidence.matrix", "evidence.prisma",
    "evidence.protocol", "critique", "hypothesis_candidates", "looks",
)  # fmt: skip


def _part(document: dict[str, Any], name: str) -> Any:
    """The part of the snapshot ``name`` says, None when it names none of ``APART``."""
    found: Any = document
    for key in name.split(".") if name in APART else [""]:
        found = found.get(key) if isinstance(found, dict) else None
    return found


def _without_the_record(document: dict[str, Any]) -> tuple[dict[str, Any], dict[str, int]]:
    """The snapshot without ``APART``, and the length of each part left out."""
    sizes = {n: len(json.dumps(p, ensure_ascii=False, default=str))
             for n in APART if (p := _part(document, n))}  # fmt: skip
    kept = {k: v for k, v in document.items() if k not in sizes}
    if isinstance(kept.get("evidence"), dict):
        kept["evidence"] = {k: v for k, v in kept["evidence"].items()
                            if f"evidence.{k}" not in sizes}  # fmt: skip
    return kept, sizes


def toolkit(context) -> list[ToolSpec]:
    @tool(
        reads_outcome=False, changes_data=False, decision=False, title="Read accepted Design inputs"
    )
    async def design_inputs(part: str = "") -> Result:
        """Read the accepted Question snapshots and the data version each was built on (its
        version id, hash, rows, column names and status, from the platform's records); a note
        says when that version was replaced. How the literature was searched and screened, the
        candidates not chosen, the critique's record and the looks are named in ``apart`` with
        their length: ``part`` (such as ``evidence.screening``) gives one of them whole."""
        found = []
        async with study_reads(context.app_state, context.workspace_id) as db:
            workspace = await db.get(Workspace, context.workspace_id)
            for link in await links.links_of(db, context.study_id):
                if link["status"] != links.ACCEPTED or link["target"]["workspace_id"] != str(
                    context.workspace_id
                ):
                    continue
                _, snapshots = await intake.received(db, workspace, link["id"])
                for pinned in snapshots:
                    data = await intake.pinned_data(db, workspace, pinned)
                    if part:
                        if (one := _part(pinned.document, part)) is not None:
                            found.append({"link_id": link["id"], "part": part, "document": one})
                        continue
                    document, apart = _without_the_record(pinned.document)
                    found.append(
                        {"link_id": link["id"], "sha256": pinned.document_sha256,
                         "document": document, "apart": apart, "data": data,
                         **({"note": intake.REPLACED}
                            if data is not None and data["status"] != "active" else {})}
                    )  # fmt: skip
        if part and not found:
            raise Refused(f"no part {part}: one of {', '.join(APART)}")
        text = json.dumps(found, ensure_ascii=False, default=str)
        return Result({"inputs": text}, words=["inputs", text])

    @tool(
        reads_outcome=False, changes_data=False, decision=True,
        title="Start the plan of a hypothesis",
        # a draft binds nothing: the researcher reads it whole and decides when the plan is fixed
        waits=lambda _arguments: False,
    )  # fmt: skip
    async def design_create(
        link_id: str,
        sha256: str,
        hypothesis_id: str,
        title: str,
        fields_json: str = "{}",
    ) -> Result:
        """Create one draft from an accepted target, using researcher-supplied intake fields. It
        asks nobody: the researcher decides on the plan when it is fixed.

        The platform fills data.workspace_id, data.clean_version_id, data.sha256 and data.rows
        from the data version the snapshot was built on (design_inputs shows it): leave them
        out; a value given must match it. Statement, direction, falsification, rivals and the
        promised contrast come from the snapshot.

        Args:
            link_id: The accepted link, from design_inputs.
            sha256: The snapshot hash, from design_inputs.
            hypothesis_id: An approved hypothesis id of that snapshot; when it holds none, the
                id of its question, which the plan then answers without a prediction.
            title: The design title, at most 120 characters.
            fields_json: A JSON object. ``data.dictionary`` is an array with one item per
                column used (name, meaning, kind, role, measured); a hypothesis ``outcome`` is
                an object naming a column. For example:
                {"data": {"source": "Bank survey, CC BY", "unit": "one client",
                "dictionary": [{"name": "income", "meaning": "Annual income",
                "kind": "numeric", "role": "outcome", "measured": "at_outcome"},
                {"name": "city", "meaning": "Client city", "kind": "categorical",
                "role": "exposure", "measured": "before_time_zero"}]},
                "researcher": {"prior_knowledge": "Only the published summary"},
                "hypotheses": [{"id": "<approved id>", "question_type": "compare_groups",
                "claim": "exploratory", "population": {"text": "Bank clients"},
                "outcome": {"column": "income"},
                "origin": {"kind": "exploration"}, "contrast": {"kind": "groups",
                "text": "Hanoi versus Hue", "groups": {"a": [{"column": "city", "op": "==",
                "value": "hanoi"}], "b": [{"column": "city", "op": "==", "value": "hue"}],
                "a_label": "Hanoi", "b_label": "Hue"}}}]}. Whether an amount goes with the outcome
                takes "contrast": {"kind": "amount", "text": "each extra hour of study",
                "exposure": {"column": "hours", "step": 1, "words": "hour of study"}} in place
                of groups: never cut the amount into two.
                kind is one of numeric, binary, categorical, ordinal, date, text, id; role one
                of outcome, exposure, candidate_predictor, covariate, id, time, unit_key,
                weight, other; measured one of before_time_zero, at_time_zero,
                after_time_zero, at_outcome, unknown. A hypothesis made after looking at the
                data has origin.kind exploration; a binary outcome names its positive_class.
        """
        from management.workspace.design.routes import _create_from_input, _input_data

        if not title.strip() or len(title) > 120:
            raise Refused("Give the design a title of at most 120 characters.")
        try:
            fields = json.loads(fields_json)
            if not isinstance(fields, dict):
                raise Refused(
                    'fields_json must be a JSON object such as {"data": {...}, "researcher": '
                    '{...}, "hypotheses": [{"id": "<approved id>", ...}]}; the design_create '
                    "description shows a full example."
                )
            async with study_reads(context.app_state, context.workspace_id) as db:
                workspace = await db.get(Workspace, context.workspace_id)
                had = {d.object_id for d in await service.designs_of(db, workspace.id)}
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
        if object_id in had:
            async with study_reads(context.app_state, context.workspace_id) as db:
                kept = await service.design_of(db, context.workspace_id, object_id)
            note = (
                "a draft of this hypothesis already exists and is unchanged: use design_decide"
                if kept.status in service.EDITABLE
                else "the plan of this hypothesis is locked and stays as it is; another plan "
                "starts when the researcher accepts a new link from the Question"
            )
            return Result({"already_exists": object_id, "next": note},
                          words=["already_exists", object_id, note])  # fmt: skip
        return Result({"created": object_id}, words=["created", object_id])

    return [design_inputs, design_create]
