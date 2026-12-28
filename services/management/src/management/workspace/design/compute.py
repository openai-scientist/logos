"""Design computations on the pinned exploration rows."""

import hashlib
import io
from uuid import UUID

import pandas as pd
from logos_agent import Refused, Result, ToolSpec, tool
from logos_agent.sandbox import feedback
from logos_data.objects import Look
from logos_data.record import MemoryRecord
from logos_dataset.rebuild import table_bytes
from logos_dataset.runs import add_run
from sqlalchemy import select

from management.datasets.models import DatasetVersion
from management.workspace import kinds, notebook, sandbox
from management.workspace.data_use import use_of, withdrawn_text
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

#: the first step of every notebook, kept with its code so the run can be made again
LOADED = 'import pandas as pd\n\ndf = pd.read_parquet("exploration.parquet")'


def rows_for(given: dict, outcomes: set[str | None]) -> dict:
    """The rows as the plans may read them. The Data notebook attaches its own outcome even when
    it was not asked for: where no plan of the family studies it, it is taken out."""
    if given["outcome"] in outcomes:
        return given
    table = pd.read_parquet(io.BytesIO(given["table"])).drop(columns=given["outcome"])
    return {**given, "table": table_bytes(table)}


def toolkit(context) -> list[ToolSpec]:
    """Compute design trade-offs with the same notebook as Question."""
    actor = Actor("agent", context.user_id, f"{context.role}:{context.model}")

    @tool(reads_outcome=True, changes_data=False, decision=False, title="Compute design trade-offs")
    async def design_compute(
        code: str,
        columns: list[str],
        comparisons: int,
        purpose: str,
        continues: str = "",
    ) -> Result:
        """Run Python on the exploration rows: ``df`` holds the columns asked for, ready to use.
        Print a JSON object of aggregate design evidence."""
        if not (code.strip() and purpose.strip() and (columns or continues)):
            raise Refused("Give the code, its purpose, and its columns or previous run ID.")
        backend = sandbox.client_and_options(context.app_state)
        if backend is None:
            raise Refused("No exploration sandbox is available.")
        async with study_reads(context.app_state, context.workspace_id) as db:
            designs = await service.designs_of(db, context.workspace_id)
            pins = {(d.data_workspace_id, d.data.clean_version_id) for d in designs}
            if len(pins) != 1:
                raise Refused("Design computations need one pinned data version for the family.")
            d = designs[0].data
            source = await db.get(Workspace, UUID(d.workspace_id))
            if source is None:
                raise Refused("The pinned data Workspace is unavailable.")
            kind = kinds.kind_of(source.kind)
            if kind.rows is None or kind.min_cell is None:
                raise Refused("The pinned Data Workspace has no exploration notebook.")
            version = d.clean_version_id
            if d.publication_id:
                publication = await db.get(DatasetVersion, UUID(d.publication_id))
                if use_of(publication) == "withdrawn" or publication.sha256 != d.clean_sha256:
                    raise Refused(withdrawn_text(publication, "design"))
                contract = (publication.source_details or {}).get("research_contract") or {}
                version = (contract.get("clean_version") or {}).get("id")
                if not version:
                    raise Refused("The pinned publication has no source clean version.")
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
                    raise Refused("Continue a successful computation from this pinned version.")
            policy = sandbox.disclosure(
                await kind.min_cell(context.app_state, db, source.id),
                open_=await scope_of(db, source) == OPEN,
            )
        earlier = prior["code"] if prior else LOADED
        read = list(dict.fromkeys([*(prior["columns"] if prior else []), *columns]))
        forbidden = {
            c.name
            for design in designs
            for c in design.data.columns
            if c.forbidden or c.measured_after_outcome
        }
        # a plan of the family studies it: no leak on these rows
        outcomes = {design.data.outcome for design in designs}
        forbidden -= outcomes
        if forbidden.intersection(read):
            raise Refused("The computation reads a forbidden or post-outcome column.")
        given = await kind.rows(
            context.app_state, source.id, version, read, max(1, comparisons), actor
        )
        given = rows_for(given, outcomes)
        looks = [look for line in given["lines"] if isinstance(look := parse(line), Look)]
        if not looks or any(
            design.data.sealed is None or look.seal != design.data.sealed.id
            for design in designs
            for look in looks
        ):
            raise Refused("A Design notebook needs the pinned seal's verified exploration rows.")
        done = await notebook.run_step(sandbox, backend, given, earlier, code, policy)
        record = MemoryRecord()
        made = add_run(
            record, command=f"{earlier}\n{code}" if earlier else code, image=sandbox.image(),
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
                "summary": purpose[:400],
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
