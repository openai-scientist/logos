"""Provision drafts from the accepted Question inputs."""

import json
from typing import Any, Literal

from logos_agent import Refused, Result, ToolSpec, tool
from logos_design import inputs
from logos_design.model import Exposure, QuestionType
from logos_question import design_input
from logos_question.data_view import stated
from pydantic import BaseModel, ValidationError

from management.core.errors import APIError
from management.workspace import links
from management.workspace.design import intake, service
from management.workspace.models import Workspace
from management.workspace.record import study_reads
from management.workspace.statements import known

#: what the snapshot records of how the question was reached, read by name: sent whole at every
#: phase it was 2.4 million characters in 15 minutes of a live run
APART = (
    "evidence.screening", "evidence.searches", "evidence.matrix", "evidence.prisma",
    "evidence.protocol", "evidence.pilots", "critique", "looks",
)  # fmt: skip


NOT_SAID = "The researcher has not said"


class Condition(BaseModel):
    column: str
    op: Literal["==", "!=", "<", "<=", ">", ">=", "in", "not_in", "is_missing"]
    value: str | int | float | bool | list[str | int | float] | None = None


class Sides(BaseModel):
    a: list[Condition]
    b: list[Condition]
    a_label: str
    b_label: str


class Compared(BaseModel):
    kind: Literal["groups", "amount", "models", "arms", "components", "none"]
    text: str
    groups: Sides | None = None
    exposure: Exposure | None = None
    arms: list[str] = []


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


async def _the_target(
    db, workspace: Workspace, link_id: str, sha256: str, hypothesis_id: str
) -> tuple[str, str, str]:
    """The one hypothesis handed on that the ids given name, the others filled in."""
    there = []
    for link in await links.links_of(db, workspace.project_id):
        if link["status"] == links.ACCEPTED and link["target"]["workspace_id"] == str(workspace.id):
            _, snapshots = await intake.received(db, workspace, link["id"])
            there += [(link["id"], s.document_sha256, h) for s in snapshots
                      if s.document for h in design_input.targets(s.document)]  # fmt: skip
    wanted = (link_id, sha256, hypothesis_id)
    found = [t for t in there if all(w in ("", x) for w, x in zip(wanted, t, strict=True))]
    if len(found) == 1:
        return found[0]
    if len({t[1:] for t in found}) == 1:  # one snapshot, handed on twice: the latest link
        return found[-1]
    listed = "; ".join(f"hypothesis_id {h}, sha256 {s}, link_id {link}" for link, s, h in there)
    raise Refused(
        ("Several hypotheses fit" if found else "No accepted hypothesis has these ids")
        + (
            f": give the ids of one: {listed}"
            if listed
            else ": the Question handed nothing on yet. The researcher accepts its link first."
        )
    )


def toolkit(context) -> list[ToolSpec]:
    @tool(
        reads_outcome=False, changes_data=False, decision=False, title="Read accepted Design inputs"
    )
    async def design_inputs(part: str = "") -> Result:
        """Read the accepted Question snapshots and the data version each was built on: its version
        id, hash, rows, columns and status (a note says when that version was replaced). How the
        literature was searched and screened, the pilots, the critique's record and the looks are
        named in ``apart`` with their length: ``part`` (such as ``evidence.screening``) gives one of
        them whole. A draft in ``hypothesis_candidates`` is an idea nobody tested: a rival to tell
        apart or an exploratory look, never a confirmed one. ``known``: when each column was
        measured and the size that matters, as they stand in the project, each beside the
        words it was read from. Take it as said; where you doubt that reading of their words, ask
        once."""
        found = []
        async with study_reads(context.app_state, context.workspace_id) as db:
            workspace = await db.get(Workspace, context.workspace_id)
            here = await known(db, workspace.project_id)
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
                    data = data and {k: v for k, v in data.items() if k != "dictionary"}
                    document, apart = _without_the_record(pinned.document)
                    found.append(
                        {"link_id": link["id"], "sha256": pinned.document_sha256,
                         "document": document, "apart": apart, "data": data,
                         **({"note": intake.REPLACED}
                            if data is not None and data["status"] == "superseded" else {})}
                    )  # fmt: skip
        if part and not found:
            raise Refused(f"no part {part}: one of {', '.join(APART)}")
        text = json.dumps(found, ensure_ascii=False, default=str)
        told = "" if part else "\n".join(stated(here))
        return Result({"inputs": text, "known": told}, words=["inputs", "known", text, told])

    @tool(
        # a draft binds nothing: the researcher reads it whole and decides when the plan is fixed
        reads_outcome=False, changes_data=False, decision=False,
        title="Start the plan of a hypothesis",
    )  # fmt: skip
    async def design_create(
        title: str,
        question_type: QuestionType,
        claim: inputs.Claim,
        outcome: str | None = None,
        positive_class: str | int | float | bool | None = None,
        horizon: str | None = None,
        contrast: Compared | None = None,
        origin: Literal["theory", "literature", "exploration"] | None = None,
        population: str | None = None,
        direction: inputs.Direction | None = None,
        prediction: str | None = None,
        hypothesis_id: str = "",
        link_id: str = "",
        sha256: str = "",
    ) -> Result:  # fmt: skip
        """Create one draft from an accepted target. It asks nobody: the researcher decides on the
        plan when it is fixed.

        Code fills in what is settled: the data version with its columns, and the snapshot's
        statement, outcome, direction, population, prediction, falsification, rivals, diagram and
        promised contrast. Give only what they lack or where the plan must differ; everything
        else of the plan, such as how a rival is told apart, is set with design_decide.

        Args:
            title: The design title, a short line; what passes 120 characters is cut.
            outcome: The outcome's column. A binary one names its ``positive_class`` unless Data
                did; ``horizon`` says when it is read.
            contrast: What is compared. Two sides take kind groups; whether an amount goes with
                the outcome takes kind amount with ``exposure``: never cut the amount into two.
            origin: Left out for a hypothesis made after looking at the data (exploration).
            hypothesis_id: An approved hypothesis id of the snapshot; when it holds none, the
                id of its question, which the plan then answers without a prediction. Left out
                where there is one, like link_id and sha256 (from design_inputs).
        """
        from management.workspace.design.routes import _create_from_input, _input_data

        read = {"column": outcome, "positive_class": positive_class, "horizon": horizon}
        spec = {
            "question_type": question_type, "claim": claim, "direction": direction,
            "prediction": prediction, "origin": origin and {"kind": origin},
            "population": population and {"text": population},
            "outcome": {k: v for k, v in read.items() if v is not None} or None,
            "contrast": contrast and contrast.model_dump(exclude_none=True),
        }  # fmt: skip
        fields: dict[str, Any] = {"researcher": {"prior_knowledge": NOT_SAID}}
        try:
            async with study_reads(context.app_state, context.workspace_id) as db:
                workspace = await db.get(Workspace, context.workspace_id)
                had = {d.object_id for d in await service.designs_of(db, workspace.id)}
                link_id, sha256, hypothesis_id = await _the_target(
                    db, workspace, link_id, sha256, hypothesis_id
                )
                fields["hypotheses"] = [
                    {"id": hypothesis_id, **{k: v for k, v in spec.items() if v is not None}}
                ]
                approved = await intake.build_input(db, workspace, link_id, sha256, fields)
                doc = inputs.DesignInput.model_validate(approved.document)
                if gaps := inputs.required_gaps(doc, hypothesis_id):
                    raise Refused("Input still needed, to give in this call: "
                                  + "; ".join(g.message for g in gaps))  # fmt: skip
                data = await _input_data(
                    context.app_state, db, workspace.project_id, context.user_id, doc
                )
            data = intake.with_conditions(data, approved)
            object_id = await _create_from_input(
                context.app_state, workspace, context.user_id, doc, hypothesis_id,
                title.strip()[:120] or "The plan", data, approved=approved, agent=True,
            )  # fmt: skip
        except (APIError, ValidationError) as error:
            raise Refused(error.message if isinstance(error, APIError) else str(error)) from error
        if object_id in had:
            async with study_reads(context.app_state, context.workspace_id) as db:
                kept = await service.design_of(db, context.workspace_id, object_id)
            note = (
                "a draft of this hypothesis already exists and is unchanged: use design_decide"
                if kept.status in service.EDITABLE
                else "the plan of this hypothesis waits for the Project Manager; it goes on with "
                "the question the researcher accepted last once they answer"
            )
            return Result({"already_exists": object_id, "next": note},
                          words=["already_exists", object_id, note])  # fmt: skip
        return Result({"created": object_id}, words=["created", object_id])

    return [design_inputs, design_create]
