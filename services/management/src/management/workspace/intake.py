"""The research sources selected for a question Run. The kernel reads them for the turns, the
context and the links of the Run, so they live here and not in the question package."""

from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from management.core.errors import APIError
from management.datasets.governance import ensure_publication_use
from management.datasets.models import DatasetVersion
from management.projects.models import ProjectFile
from management.workspace import objects, runs
from management.workspace.data_use import use_of, withdrawn_text
from management.workspace.models import StudyRecord, Workspace

DOCUMENT_KINDS = ("pdf", "docx", "text")


class DocumentSelection(BaseModel):
    file_id: UUID
    sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")


class QuestionIntake(BaseModel):
    mode: Literal["literature_only", "dsw"]
    objective: str | None = Field(default=None, max_length=2000)
    documents: list[DocumentSelection] = Field(default_factory=list, max_length=100)
    public_sources: Literal["selected_only", "search_allowed", "propose_first"] = "propose_first"


async def snapshot(db: AsyncSession, project_id: UUID, intake: QuestionIntake) -> dict:
    """Resolve the submitted file choices to the versions the platform actually stores."""
    documents = []
    for selection in {d.file_id: d for d in intake.documents}.values():
        file = await db.get(ProjectFile, selection.file_id)
        if file is None or file.project_id != project_id or file.kind not in DOCUMENT_KINDS:
            raise APIError(422, "DOCUMENT_UNAVAILABLE", "Select a readable project document")
        if selection.sha256 is not None and selection.sha256 != file.sha256:
            raise APIError(
                409, "DOCUMENT_CHANGED", f"The selected file {file.original_filename} changed"
            )
        documents.append(
            {"file_id": str(file.id), "sha256": file.sha256, "name": file.original_filename}
        )
    return {**intake.model_dump(exclude={"documents"}), "documents": documents}


async def check_documents(db: AsyncSession, project_id: UUID, intake: dict) -> None:
    """An approved document may have been removed while the Link waited for Accept."""
    for item in intake["documents"]:
        file = await db.get(ProjectFile, UUID(item["file_id"]))
        if file is None or file.project_id != project_id or file.kind not in DOCUMENT_KINDS:
            raise APIError(409, "DOCUMENT_UNAVAILABLE", "An approved document is unavailable")
        if file.sha256 != item["sha256"]:
            raise APIError(409, "DOCUMENT_CHANGED", "An approved document changed")


async def current(db: AsyncSession, workspace: Workspace) -> runs.Run | None:
    if workspace.kind != "question":
        return None
    history = await runs.runs_of(db, workspace.id)
    return history[-1] if history and "question_intake" in history[-1].data else None


async def inputs(db: AsyncSession, workspace: Workspace):
    pins = await objects.active_inputs(db, workspace.id)
    run = await current(db, workspace)
    if run is None:
        return pins
    binding = run.data.get("question_data") or {}
    return [
        pin
        for pin in pins
        if (str(pin.id), pin.object_id, pin.version, str(pin.source_workspace_id))
        == (
            binding.get("input_id"),
            binding.get("object_id"),
            binding.get("version"),
            binding.get("workspace_id"),
        )
    ]


async def unavailable_publication(
    db: AsyncSession,
    row: StudyRecord,
    manifest: dict | None,
    binding: dict,
) -> str | None:
    if manifest is None:
        return "The accepted publication has no verified product manifest."
    producer, result = manifest["producer"], manifest["result"]
    version_id = binding.get("dataset_version_id")
    if (
        not version_id
        or manifest["sha256"] != binding.get("product_sha256")
        or producer["run_id"] != binding.get("run_id")
        or producer["workspace_id"] != binding.get("workspace_id")
        or row.payload["data"].get("dataset_version_id") != version_id
        or result.get("dataset_sha256") != binding.get("dataset_sha256")
    ):
        raise APIError(409, "PRODUCT_INTEGRITY", "The publication differs from the accepted input")
    published = await db.get(DatasetVersion, UUID(version_id))
    if use_of(published) == "withdrawn":
        return withdrawn_text(published, "question")
    if published.kind != "published" or published.sha256 != binding.get("dataset_sha256"):
        raise APIError(409, "PRODUCT_INTEGRITY", "The data version differs from the accepted input")
    try:
        await ensure_publication_use(db, row.study_id, published)
    except APIError as error:
        if error.status_code != 403:
            raise
        return error.message
    return None


async def files_for_run(db: AsyncSession, workspace: Workspace):
    """Yield the selected IDs and their checked files, including missing selections for the UI."""
    run = await current(db, workspace)
    if run is None:
        for file in await db.scalars(
            select(ProjectFile)
            .where(ProjectFile.project_id == workspace.project_id)
            .order_by(ProjectFile.created_at.asc())
        ):
            yield None, file
        return
    for item in run.data["question_intake"]["documents"]:
        file = await db.get(ProjectFile, UUID(item["file_id"]))
        if file is not None and (
            file.project_id != workspace.project_id
            or file.kind not in DOCUMENT_KINDS
            or file.sha256 != item["sha256"]
        ):
            file = None
        yield item, file
