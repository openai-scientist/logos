"""Design computations on the pinned exploration rows."""

import hashlib
import io
from typing import Annotated
from uuid import UUID

import pandas as pd
from logos_agent import Refused, Result, ToolSpec, tool
from logos_agent.sandbox import feedback
from logos_data.objects import Look
from logos_data.record import MemoryRecord
from logos_dataset.rebuild import table_bytes
from logos_dataset.runs import add_run
from pydantic import Field
from sqlalchemy import select

from management.core.errors import APIError
from management.workspace import kinds, notebook, sandbox
from management.workspace.data_use import usable
from management.workspace.design import facts, service
from management.workspace.exposure import OPEN, scope_of
from management.workspace.models import StudyRecord, Workspace
from management.workspace.record import (
    COMPUTE,
    CORE,
    Actor,
    append_record,
    parse,
    study_reads,
    study_writes,
)

NO_ROWS = (
    "This plan's data version has no rows known to be open beside those kept for the final check: "
    "ask Data to publish one that has (design_request), or plan without this number and say so."
)
#: the first step of every notebook, kept with its code so the run can be made again
LOADED = 'import pandas as pd\n\ndf = pd.read_parquet("exploration.parquet")'


def rows_for(given: dict, outcomes: set[str | None]) -> dict:
    """The rows as the plans may read them. The Data notebook attaches its own outcome even when
    it was not asked for: where no plan of the family studies it, it is taken out."""
    if given["outcome"] in outcomes:
        return given
    table = pd.read_parquet(io.BytesIO(given["table"])).drop(columns=given["outcome"])
    return {**given, "table": table_bytes(table)}


def open_to(looks: list, designs: list) -> bool:
    """Whether the rows read are open to every plan: read under the division its own kept rows are
    from. A plan that keeps none aside may read them all."""
    kept = {d.data.sealed.id for d in designs if d.data.sealed is not None}
    return bool(looks) and all(look.seal == id_ for look in looks for id_ in kept)


def toolkit(context) -> list[ToolSpec]:
    """Compute design trade-offs with the same notebook as Question."""
    actor = Actor("agent", context.user_id, f"{context.role}:{context.model}")

    @tool(reads_outcome=True, changes_data=False, decision=False, title="Compute design trade-offs")
    async def design_compute(
        code: str,
        columns: list[str],
        comparisons: Annotated[
            int, Field(description="How many relations with the outcome the code looks at")
        ],
        purpose: str,
        continues: Annotated[
            str, Field(description="The run id this code goes on from, its variables kept")
        ] = "",
    ) -> Result:
        """Run Python on the exploration rows: ``df`` holds the columns asked for, ready to use.
        Print a JSON object of aggregate design evidence."""
        if not (code.strip() and (columns or continues)):
            raise Refused("Give the code with the columns it reads, or the run id it goes on from.")
        backend = sandbox.client_and_options(context.app_state)
        if backend is None:
            raise Refused("No sandbox runs code now: go on with the numbers design_read gives, and "
                          "say in the plan what was not checked.")  # fmt: skip
        async with study_reads(context.app_state, context.workspace_id) as db:
            designs = await service.designs_of(db, context.workspace_id)
            if not designs:
                raise Refused("There is no draft yet: create one with design_create first.")
            # a locked plan keeps the version it was locked on: the open one says which is read
            d = next((x for x in reversed(designs) if not x.locked), designs[-1]).data
            designs = [x for x in designs if x.data.clean_version_id == d.clean_version_id]
            source = await db.get(Workspace, UUID(d.workspace_id))
            kind = kinds.kind_of(source.kind) if source is not None else None
            if kind is None or kind.rows is None or kind.min_cell is None:
                raise Refused(NO_ROWS)
            version = d.clean_version_id
            if d.publication_id:
                try:
                    publication = await usable(
                        db, source.project_id, d.publication_id, "design", d.clean_sha256
                    )
                except APIError as error:
                    raise Refused(error.message) from error
                contract = (publication.source_details or {}).get("research_contract") or {}
                version = (contract.get("clean_version") or {}).get("id")
                if not version:
                    raise Refused(NO_ROWS)
            prior = None
            if continues:
                prior = await db.scalar(
                    select(StudyRecord.payload)
                    .where(
                        StudyRecord.workspace_id == context.workspace_id,
                        StudyRecord.kind == COMPUTE,
                        StudyRecord.payload["run_id"].as_string() == continues,
                    )
                    .order_by(StudyRecord.seq.desc())
                    .limit(1)
                )
                if not prior or not prior["succeeded"] or prior["pin"] != d.clean_version_id:
                    ran = await db.scalars(
                        select(StudyRecord.payload["run_id"].as_string()).where(
                            StudyRecord.workspace_id == context.workspace_id,
                            StudyRecord.kind == COMPUTE,
                            StudyRecord.payload["pin"].as_string() == d.clean_version_id,
                            StudyRecord.payload["succeeded"].as_boolean(),
                        ).order_by(StudyRecord.seq)
                    )  # fmt: skip
                    raise Refused(
                        f"{continues} is no computation that succeeded on this data version: one "
                        f"of {', '.join(dict.fromkeys(ran)) or 'none yet'}, or leave it out."
                    )
            least = await kind.min_cell(context.app_state, db, source.id)
            open_ = await scope_of(db, source) == OPEN
        earlier = prior["code"] if prior else LOADED
        read = list(dict.fromkeys([*(prior["columns"] if prior else []), *columns]))
        forbidden = {c for design in designs for c in design.data.leaking()}
        # a plan of the family studies it: no leak on these rows
        outcomes = {
            o for design in designs
            for o in (design.data.outcome, design.decisions and design.decisions.outcome) if o
        }  # fmt: skip
        if barred := sorted(forbidden.intersection(read) - outcomes):
            raise Refused(
                f"{', '.join(barred)}: forbidden, or known only after the outcome. Leave it out: "
                "a plan chosen with it would leak."
            )
        given = await kind.rows(
            context.app_state, source.id, version, read, max(1, comparisons), actor
        )
        policy = sandbox.disclosure(least, open_=open_ and not given["limited"])
        given = rows_for(given, outcomes)
        looks = [look for line in given["lines"] if isinstance(look := parse(line), Look)]
        if not open_to(looks, designs):
            raise Refused(NO_ROWS)
        done = await notebook.run_step(sandbox, backend, given, earlier, code, policy)
        record = MemoryRecord()
        made = add_run(
            record, command=f"{earlier}\n{code}" if earlier else code, image=sandbox.image(backend),
            version_id=version,
            tables={"exploration.parquet": hashlib.sha256(given["table"]).hexdigest()},
            execution_status=done.execution_status, output_status=done.output_status,
            reason_code=done.reason_code, exit_code=done.exit_code, output=done.output,
            reads_outcome=True,
        )  # fmt: skip
        async with study_writes(context.app_state, context.workspace_id) as db:
            payload = {
                CORE: record.lines[-1],
                "run_id": made.id,
                "pin": d.clean_version_id,
                "code": made.command,
                "columns": read,
                "summary": purpose,
                "succeeded": made.execution_status == "succeeded",
            }
            row = await append_record(
                db, context.workspace_id, kind=COMPUTE, payload=payload,
                actor_kind=actor.kind, actor_user_id=actor.user_id, actor_label=actor.label,
            )  # fmt: skip
            for look in looks:
                kept = MemoryRecord()
                kept.append(
                    Look(
                        **{
                            **look.model_dump(exclude={"id"}),
                            "sequence": row.seq,
                            "based_on": [*look.based_on, made.id],
                        }
                    )
                )
                await append_record(
                    db, context.workspace_id, kind=facts.COMPUTE_LOOK,
                    payload={CORE: kept.lines[0], "run_id": made.id, "computation": str(row.id),
                             "pin": d.clean_version_id, "data_sha256": d.clean_sha256,
                             "seal_id": look.seal, "columns": look.columns,
                             "summary": "Exploration rows read for experimental design."},
                    actor_kind=actor.kind, actor_user_id=actor.user_id, actor_label=actor.label,
                )  # fmt: skip
        out = feedback(done, made.id, policy)
        return Result(out, words=[made.id])

    return [design_compute]
