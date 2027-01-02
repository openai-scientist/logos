"""The routes of an Execution Workspace: read the family and its state, start the runs, open the
sealed rows once, record a deviation, read the family, write a conclusion, assemble the research
package and download it. Reading needs the project; the others need a member who contributes. A
route on a Workspace of another kind answers 409 WRONG_WORKSPACE_KIND."""

from __future__ import annotations

import json
from typing import Any, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, Request, Response
from logos_execution.contents import answers_section, review_rounds
from logos_execution.phases import PLAN
from logos_execution.words import verdict
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from management.core.errors import APIError
from management.core.responses import ApiResponse, ok
from management.core.sessions import Principal, require_active_csrf, require_active_principal
from management.db.session import get_db
from management.workspace import result_files, runs
from management.workspace.access import open_workspace
from management.workspace.execution import initiative, service
from management.workspace.execution.agent import data_usable
from management.workspace.models import Workspace
from management.workspace.record import study_reads

router = APIRouter(
    prefix="/{project_id}/workspaces/{workspace_id}/execution", tags=["workspace execution"]
)


class RunsStart(BaseModel):
    part: Literal["development", "sealed"] = "development"
    #: the designs to run; every one that runs this part when empty
    designs: list[str] = Field(default_factory=list, max_length=20)


class SealOpening(BaseModel):
    reason: str = Field(min_length=1, max_length=4000)


class AnalysisWithdrawIn(BaseModel):
    reason: str = Field(min_length=20, max_length=2000)


class DeviationIn(BaseModel):
    design: str = Field(min_length=1, max_length=200)
    what: str = Field(min_length=1, max_length=2000)
    why: str = Field(min_length=1, max_length=4000)
    changes_test: bool
    #: the number of an earlier deviation of the same design (1 for the first recorded) whose
    #: words these replace; the record keeps both
    revises: int | None = Field(default=None, ge=1)


class ConclusionIn(BaseModel):
    member: str = Field(min_length=1, max_length=200)
    text: str = Field(min_length=1, max_length=8000)
    #: the text is the assistant's draft as it was shown, not rewritten
    from_draft: bool = False


class RoundTwoIn(BaseModel):
    member: str = Field(min_length=1, max_length=200)
    note: str = Field(default="", max_length=2000)


class PackageIn(BaseModel):
    title: str = Field(min_length=1, max_length=300)


async def _workspace(
    db: AsyncSession, principal: Principal, project_id: UUID, workspace_id: UUID, *, write: bool
) -> Workspace:
    row = await open_workspace(db, principal, project_id, workspace_id, write=write)
    service.ensure_execution(row)
    await db.commit()
    return row


def _view(state: service.State, usable: bool | None) -> dict[str, Any]:
    f = state.family
    work = service.work(state) if f is not None else None
    if f is None:
        return {"family": None, "note": "Accept an approved link from Experimental Design."}

    def run(key, body, status):
        design, part = key
        out = {"design": design, "part": part, "status": status, "job_id": body.get("job_id")}
        if status == "done":
            out |= {
                "failure": body.get("failure"),
                "result": body.get("result"),
                "result_sha256": body.get("result_sha256"),
                "check": body.get("check"),
                "environment": (body.get("environment") or {}).get("id"),
                "seconds": body.get("seconds"),
                "at": body.get("at"),
            }
        elif status == "running":  # past it, a run no process finished shows as interrupted
            out["deadline"] = body.get("deadline")
            out["stage"] = service.stage_of(body.get("job_id"))
        return out

    runs = [run(k, v, "done") for k, v in state.done.items()]
    runs += [run(k, v, "running") for k, v in state.running.items()]
    runs += [run(k, v, "interrupted") for k, v in state.interrupted.items()]
    for (design, part, fork), body in state.forks.items():
        runs.append({**run((design, part), body, body["status"]), "fork": fork})
    cleanings = {
        d: {k: body.get(k) for k in ("status", "failure", "at")} | (body.get("cleanings") or {})
        for (d, _, _), body in state.cleanings.items()
    }
    return {
        "family": {
            **f.ref,
            "key": f.key,
            "combine": f.combine,
            "data": f.data,
            "members": [
                {
                    k: m[k]
                    for k in (
                        "design_id",
                        "version",
                        "title",
                        "member",
                        "kind",
                        "primary",
                        "level",
                        "lock_hash",
                        "run_sha256",
                    )
                }  # fmt: skip
                | {"statement": f.protocols[m["design_id"]].question.text}
                for m in f.members
            ],
            "confirms": f.confirms,
            "parts": {d: f.parts(d) for d in f.protocols},
        },
        "data_readable": usable,
        "runs": runs,
        # by design, the locked answer beside the other ways to clean the data
        "cleanings": cleanings,
        "seal": state.seal,
        # what the sealed rows cannot show, known before they are opened (they open once)
        "seal_warnings": state.seal_warnings(),
        "deviations": [d.model_dump(mode="json") for d in state.deviations],
        "reading": state.reading,
        # one answer per hypothesis, by code from the reading; empty before it
        "answers": [{**a, "answer_text": verdict(a)} for a in answers_section(work)],
        "rounds": state.rounds,
        "conclusions": state.conclusions,
        # concluded with the sealed rows closed: exploration, and a package says so first
        "initial": state.initial,
        # the assistant's drafts wait for the researcher; they are never a conclusion
        "drafts": state.drafts,
        # beside the field they write in, until they have concluded something
        "try_first": PLAN.to_try("read") if state.reading and not state.conclusions else None,
        "analyses": [
            {
                k: a.get(k)
                for k in (
                    "seq",
                    "design",
                    "member",
                    "part",
                    "fork",
                    "purpose",
                    "result",
                    "failure",
                    "reproduced",
                    "level",
                    "at",
                )
            }
            for a in state.analyses
        ],  # fmt: skip
        "requests": state.requests,
        # every independent review, its points as they stand now
        "reviews": review_rounds(work),
        "asked": [{k: a.get(k) for k in ("moment", "turn_id", "session_id")} for a in state.asked],
        "package": None
        if state.package is None
        else {k: state.package[k] for k in ("object_id", "version", "title", "stale", "sha256")}
        | {"unopened": bool(state.package.get("unopened"))},
    }


async def _state(request: Request, workspace: Workspace) -> dict[str, Any]:
    async with study_reads(request.app.state, workspace.id) as db:
        state = await service.state_of(db, workspace)
        view = _view(state, await data_usable(db, state))
        if state.package:
            view["package"]["withdrawn"] = await service.withdrawn_note(db, state.package)
        return view


@router.get("", response_model=ApiResponse[dict[str, Any]])
async def execution_state(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """The family handed on, each run with its frozen result, the seal, the deviations, the
    reading, the conclusions and the package."""
    workspace = await _workspace(db, principal, project_id, workspace_id, write=False)
    return ok(await _state(request, workspace))


@router.post("/runs", status_code=202, response_model=ApiResponse[dict[str, Any]])
async def start_runs(
    project_id: UUID,
    workspace_id: UUID,
    body: RunsStart,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """Start the runs of a part of the rows, in parallel; a frozen result is never run again."""
    workspace = await _workspace(db, principal, project_id, workspace_id, write=True)
    started = await service.start_runs(
        request.app.state, workspace, body.part, body.designs or None, user_id=principal.user.id
    )
    return ok({"started": started})


@router.post("/seal", response_model=ApiResponse[dict[str, Any]])
async def open_seal(
    project_id: UUID,
    workspace_id: UUID,
    body: SealOpening,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """Open the sealed rows once for the family, with the reason, and run its confirmations."""
    workspace = await _workspace(db, principal, project_id, workspace_id, write=True)
    return ok(
        await service.open_seal(
            request.app.state, workspace, body.reason, user_id=principal.user.id
        )  # fmt: skip
    )


@router.post("/deviations", status_code=201, response_model=ApiResponse[dict[str, Any]])
async def add_deviation(
    project_id: UUID,
    workspace_id: UUID,
    body: DeviationIn,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """Record a change from a locked Protocol: what, why, and whether it changes a test. Whether
    a result had been seen is read from the record, not asked. With ``revises``, reword an
    earlier one: the record keeps its first words and when it was declared."""
    workspace = await _workspace(db, principal, project_id, workspace_id, write=True)
    found = await service.add_deviation(
        request.app.state, workspace, body.design, body.what, body.why, body.changes_test,
        user_id=principal.user.id, revises=body.revises,
    )  # fmt: skip
    return ok(found.model_dump(mode="json"))


@router.post(
    "/analyses/{analysis}/withdraw", status_code=201, response_model=ApiResponse[dict[str, Any]]
)
async def withdraw_analysis(
    project_id: UUID,
    workspace_id: UUID,
    analysis: int,
    body: AnalysisWithdrawIn,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """Withdraw an analysis found invalid after it ran, with why: it stays in the record and the
    package, and its results are not reported. Again on a withdrawn analysis, reword its why."""
    workspace = await _workspace(db, principal, project_id, workspace_id, write=True)
    return ok(
        await service.withdraw_analysis(
            request.app.state, workspace, analysis, body.reason, user_id=principal.user.id
        )
    )


@router.post("/read", response_model=ApiResponse[dict[str, Any]])
async def read_results(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """Read the family together once every result is in: frozen."""
    workspace = await _workspace(db, principal, project_id, workspace_id, write=True)
    found = await service.read_results(request.app.state, workspace, user_id=principal.user.id)
    initiative.go_on(request.app.state, workspace.id, principal.user.id)
    return ok(found)


@router.post("/round-two", status_code=201, response_model=ApiResponse[dict[str, Any]])
async def approve_round_two(
    project_id: UUID,
    workspace_id: UUID,
    body: RoundTwoIn,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """Approve the draft of a second round for a hypothesis whose answer is still open."""
    workspace = await _workspace(db, principal, project_id, workspace_id, write=True)
    found = await service.approve_round_two(
        request.app.state, workspace, body.member, body.note, user_id=principal.user.id
    )
    return ok(found)


@router.post("/conclusions", status_code=201, response_model=ApiResponse[dict[str, Any]])
async def conclude(
    project_id: UUID,
    workspace_id: UUID,
    body: ConclusionIn,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """The researcher's own conclusion for one hypothesis, after the reading. While the sealed
    rows are closed and the development runs are in, it is kept as an initial conclusion:
    exploration, with what those rows say, and the seal unspent."""
    workspace = await _workspace(db, principal, project_id, workspace_id, write=True)
    found = await service.conclude(
        request.app.state,
        workspace,
        body.member,
        body.text,
        user_id=principal.user.id,
        from_draft=body.from_draft,
    )
    initiative.go_on(request.app.state, workspace.id, principal.user.id)
    return ok(found)


@router.post("/package", status_code=201, response_model=ApiResponse[dict[str, Any]])
async def assemble(
    project_id: UUID,
    workspace_id: UUID,
    body: PackageIn,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """Assemble the research package: the four Workspaces' products by hash, the cleaned table,
    the report, the results, the Protocols, the run functions and the RO-Crate of the runs."""
    workspace = await _workspace(db, principal, project_id, workspace_id, write=True)
    row = await service.assemble(request.app.state, workspace, body.title,
                                 user_id=principal.user.id)  # fmt: skip
    initiative.go_on(request.app.state, workspace.id, principal.user.id)
    data = row.payload["data"]
    return ok({"object_id": row.object_id, "version": row.version, "stale": data["stale"],
               "sha256": data["sha256"], "files": service.package_names(data)})  # fmt: skip


async def _assembled_in(
    db: AsyncSession, workspace: Workspace, run_id: str
) -> dict[str, Any] | None:
    run = await runs.run_of(db, workspace.id, run_id)
    return await service.package_of(db, workspace, run.holds)


async def _package_in(db: AsyncSession, workspace: Workspace, run_id: str) -> dict[str, Any]:
    if (package := await _assembled_in(db, workspace, run_id)) is None:
        raise APIError(404, "NOT_FOUND", "No package was assembled in this Run")
    return package


@router.get("/package/contents", response_model=ApiResponse[dict[str, Any]])
async def package_contents(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    run_id: str | None = None,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[dict[str, Any]]:
    """The contents of the research package, as data: the assembled package's when there is one
    (``assembled: true``), otherwise what the Workspaces hold so far. ``run_id``: the package
    assembled in that Run, whatever replaced it since; before it has one, what the Run holds."""
    workspace = await _workspace(db, principal, project_id, workspace_id, write=False)
    async with study_reads(request.app.state, workspace.id) as reads:
        state = await service.state_of(reads, workspace)
        if state.family is None:
            raise APIError(404, "NOT_FOUND", "No family is pinned yet")
        package = await _assembled_in(reads, workspace, run_id) if run_id else state.package
        stored = (package or {}).get("files", {}).get("contents.json")
        if stored is not None:
            return ok({"assembled": True, **json.loads(stored)})
        found = await service.contents_of(reads, workspace, state, "Research package (draft)")
    return ok({"assembled": False, **found})


@router.get("/package.zip")
async def download_package(
    project_id: UUID,
    workspace_id: UUID,
    request: Request,
    run_id: str | None = None,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> Response:
    """The assembled package, its cleaned table with it, for whoever may read the project.
    ``run_id``: the one assembled in that Run, whatever replaced it since."""
    workspace = await _workspace(db, principal, project_id, workspace_id, write=False)
    async with study_reads(request.app.state, workspace.id) as reads:
        package = (
            await _package_in(reads, workspace, run_id)
            if run_id
            else (await service.state_of(reads, workspace)).package
        )
        withdrawn = package and await service.withdrawn_note(reads, package)
    if package is None:
        raise APIError(404, "NOT_FOUND", "No package was assembled yet")
    if package.get("table"):
        await result_files.delivered(
            db, principal, project_id, "workspace", workspace.id, "research-package.zip"
        )
    return result_files.sent(
        await service.zipped(request.app.state.file_store, package, withdrawn),
        "application/zip",
        {"Content-Disposition": 'attachment; filename="research-package.zip"'},
    )
