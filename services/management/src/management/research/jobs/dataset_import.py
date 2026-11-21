"""An engine asks the Platform to fetch one public dataset file into the run's project."""

import asyncio
import dataclasses
import ipaddress
import urllib.request
from datetime import UTC, datetime
from tempfile import SpooledTemporaryFile
from typing import IO
from urllib.parse import urlsplit
from uuid import UUID, uuid4

import httpx
from fastapi import APIRouter, Depends, Request
from logos_connectors.checksum import Digests, Hashing, compare
from logos_connectors.errors import ConnectorError
from logos_connectors.licence import classify, refuse_unless_redistributable
from logos_contract import IMPORT_HOSTS, ArtifactRef, DatasetImport, paths
from sqlalchemy import select

from management.audit.service import record_audit
from management.core.engine_auth import require_engine_service
from management.core.errors import APIError
from management.core.sessions import Principal
from management.datasets.dataset_ingest import (
    MAX_NAME_LENGTH,
    create_dataset_with_version,
    ensure_file_type_allowed,
    upload_target,
)
from management.datasets.models import Dataset, DatasetVersion
from management.datasets.service import FILE_TYPES, receive_csv, require_accepted_extension
from management.db.session import get_db
from management.identity.models import User
from management.infra.file_store import FileStore, get_file_store, safe_filename
from management.research.jobs.engine_routes import CLOSED_STAGE_STATUSES
from management.research.models import ResearchRun, StageRun
from management.research.orchestrator import dataset_ref
from management.research.stage_runs import append_run_event

DOWNLOAD_TIMEOUT_SECONDS = 60.0
MAX_REDIRECTS = 3
CHUNK_BYTES = 1 << 16
# Held in memory up to this size; a larger file spills to disk while it downloads.
MEMORY_BYTES = 8 << 20
MAX_DESCRIPTION_LENGTH = 5000

router = APIRouter(dependencies=[Depends(require_engine_service)], tags=["engine callbacks"])


def _not_allowed(detail: str) -> APIError:
    return APIError(
        422,
        "IMPORT_HOST_NOT_ALLOWED",
        f"{detail} Choose a file from a listed public dataset host over https.",
    )


def _https_host(url: str) -> str | None:
    try:
        parts = urlsplit(url)
        host, port = parts.hostname, parts.port
    except ValueError:
        raise _not_allowed("The file address is not a valid URL.") from None
    if parts.scheme != "https" or port not in (None, 443):
        raise _not_allowed("The file address must use https on the standard port.")
    return host


def _require_allowed_url(source: str, file_url: str) -> None:
    hosts = IMPORT_HOSTS.get(source)
    if hosts is None:
        raise _not_allowed(f"The source {source!r} is not one the Platform imports from.")
    host = _https_host(file_url)
    if host not in hosts:
        raise _not_allowed(f"The host {host!r} is not a {source} host the Platform imports from.")


async def _addresses(host: str) -> list[str]:
    infos = await asyncio.get_running_loop().getaddrinfo(host, 443)
    return [info[4][0] for info in infos]


def _hop_guard(source: str):
    async def check(request: httpx.Request) -> None:
        """Runs before every request, redirects included. A listed host may redirect to its
        storage host (Dataverse and Figshare files are served from cloud storage), which is taken
        only over https and only when every address it resolves to is a public one."""
        host = _https_host(str(request.url))
        if host in IMPORT_HOSTS[source]:
            return
        try:
            addresses = await _addresses(host or "")
        except OSError:
            raise _not_allowed(f"The host {host!r} could not be resolved.") from None
        if not addresses or not all(ipaddress.ip_address(a).is_global for a in addresses):
            raise _not_allowed(f"The host {host!r} is not a public address.")

    return check


async def _peer_guard(response: httpx.Response) -> None:
    """Runs on every response, redirects included, before any body byte is read. The connection
    may have resolved the name again after `_hop_guard`, so the address actually connected to must
    be a public one. The real network stream always reports it; a transport without a network
    stream (a test double) reports none, and then the pre-request check is the only guard.
    Behind an https proxy the peer is the proxy, not the host: the check is skipped and the
    pre-request check (which still runs on every hop) is the only guard."""
    if urllib.request.getproxies().get("https"):
        return
    stream = response.extensions.get("network_stream")
    peer = stream.get_extra_info("server_addr") if stream is not None else None
    if not peer:
        return
    try:
        is_public = ipaddress.ip_address(peer[0]).is_global
    except (ValueError, TypeError, IndexError):
        is_public = False
    if not is_public:
        raise _not_allowed(f"The host {response.request.url.host!r} is not a public address.")


#: One stable code per refusal the gate and the verification can produce. The messages say what
#: to do next: a refusal with no next step is how someone is pushed into looking for a workaround.
_REFUSALS = {
    "checksum_mismatch": (
        422,
        "IMPORT_CHECKSUM_MISMATCH",
        "The downloaded file is not the file this repository published, so nothing was stored. "
        "The record may have been replaced since it was found. Search for it again.",
    ),
    "licence_not_redistributable": (
        422,
        "IMPORT_LICENCE_NOT_REDISTRIBUTABLE",
        "The terms of this dataset forbid copying it to shared storage, so it cannot be imported "
        "here. Read it with a local runner instead, where the file stays on your own machine.",
    ),
    "licence_unconfirmed": (
        422,
        "IMPORT_LICENCE_UNCONFIRMED",
        "The terms of this dataset are not recorded. Confirm that you read them and they allow "
        "redistribution, or read it with a local runner instead, where the file stays on your "
        "own machine.",
    ),
}


def _refused(error: ConnectorError) -> APIError:
    """Turn a core refusal into the Platform's own answer, keeping the reason stable."""
    status, code, message = _REFUSALS[error.reason]
    return APIError(status, code, message)


def _require_redistributable(licence: str | None, *, confirmed: bool) -> str:
    """Refuse a dataset whose terms do not allow it to reach shared storage, and say which class
    it fell in so the version can record the decision.

    Asked before anything is downloaded or created, so a refusal leaves no dataset, no version and
    no stored object behind.

    The two refusals are not symmetric. Unrecorded terms are confirmable because confirming them
    asserts a fact the researcher can establish by reading them and the system cannot. Terms that
    already forbid redistribution are not confirmable at all: there is no fact left to assert, and
    the researcher is not a party to those terms and cannot waive them on the rights holder's
    behalf. Making the two classes behave alike would turn the gate into a documented route to
    breaking someone else's terms.
    """
    licence_class = classify(licence)
    try:
        refuse_unless_redistributable(licence_class, confirmed=confirmed)
    except ConnectorError as error:
        raise _refused(error) from None
    return licence_class


def _download_failed(detail: str) -> APIError:
    return APIError(
        502,
        "IMPORT_DOWNLOAD_FAILED",
        f"The public dataset host could not deliver the file ({detail}). "
        "Try again later or choose another file.",
    )


def _too_large(max_bytes: int) -> APIError:
    return APIError(
        413,
        "DATASET_TOO_LARGE",
        f"The file is larger than the {max_bytes} bytes a dataset may take. Choose a smaller file.",
    )


async def _download(
    transport: httpx.AsyncBaseTransport | None, source: str, file_url: str, max_bytes: int
) -> tuple[IO[bytes], Digests]:
    """The file at `file_url` in a temporary file, with the digests of the bytes that arrived.

    The digests are taken in this loop rather than from the finished file. The file may have
    spilled to disk, so a second pass would read a dataset-sized file again for nothing; and an
    Excel workbook is stored as the CSV of its first sheet, so the stored object's own hash
    describes converted content and could never equal what the repository published. What a
    repository published is about the bytes it served, which is what goes past here.

    The caller closes the handle.
    """
    handle = SpooledTemporaryFile(max_size=MEMORY_BYTES)  # noqa: SIM115 - the caller closes it
    hashing = Hashing()
    try:
        async with (
            httpx.AsyncClient(
                transport=transport,
                follow_redirects=True,
                max_redirects=MAX_REDIRECTS,
                timeout=DOWNLOAD_TIMEOUT_SECONDS,
                event_hooks={"request": [_hop_guard(source)], "response": [_peer_guard]},
            ) as client,
            client.stream("GET", file_url) as response,
        ):
            if not response.is_success:
                raise _download_failed(f"HTTP {response.status_code}")
            declared = response.headers.get("content-length", "")
            if declared.isascii() and declared.isdigit() and int(declared) > max_bytes:
                raise _too_large(max_bytes)
            size = 0
            async for chunk in response.aiter_bytes(CHUNK_BYTES):
                size += len(chunk)
                if size > max_bytes:
                    raise _too_large(max_bytes)
                handle.write(chunk)
                hashing.update(chunk)
    except httpx.HTTPError as exc:
        handle.close()
        raise _download_failed(type(exc).__name__) from None
    except BaseException:
        handle.close()
        raise
    handle.seek(0)
    return handle, hashing.done()


def _dataset_name(title: str, filename: str) -> str:
    name = " ".join(title.split())[:MAX_NAME_LENGTH].strip()
    return name if len(name) >= 2 else filename


def _require_no_dataset(run: ResearchRun) -> None:
    if run.dataset_version_id is not None:
        raise APIError(
            409,
            "RUN_HAS_DATASET",
            "This run already has a dataset. Start a new run to use another one.",
        )


@router.post(
    paths.PLATFORM_ENGINE_RUN_BASE + paths.CALLBACK_DATASET_IMPORT,
    response_model=ArtifactRef,
)
async def import_public_dataset(
    engine_key: str,
    stage_run_id: UUID,
    body: DatasetImport,
    request: Request,
    db=Depends(get_db, scope="function"),
    store: FileStore = Depends(get_file_store),
) -> ArtifactRef:
    """Download the file, store it as a dataset version of the run's project and attach it to
    the run. The answer is the run's dataset input, as the stage would have received it."""
    stage = await db.scalar(
        select(StageRun).where(StageRun.id == stage_run_id, StageRun.engine_key == engine_key)
    )
    if stage is None:
        raise APIError(404, "NOT_FOUND", "Stage run was not found")
    if stage.status in CLOSED_STAGE_STATUSES:
        raise APIError(409, "STAGE_CLOSED", "Stage run is closed")
    _require_allowed_url(body.source, body.file_url)
    licence_class = _require_redistributable(body.license, confirmed=body.licence_confirmed)
    run = await db.get(ResearchRun, stage.research_run_id)
    _require_no_dataset(run)
    project_id, run_id, creator_id = run.project_id, run.id, run.created_by_user_id

    filename = safe_filename(body.filename, "dataset.csv")
    extension = require_accepted_extension(filename)
    name = _dataset_name(body.title, filename)
    data, dataset_id = await upload_target(db, project_id, name)
    if extension != ".zip":
        # A zip holds its type inside; it is checked once the file is read.
        ensure_file_type_allowed(data, FILE_TYPES[extension])

    settings = request.app.state.settings
    # No transaction stays open while the file downloads.
    await db.rollback()
    handle, digests = await _download(
        request.app.state.public_download_transport,
        body.source,
        body.file_url,
        settings.dataset_max_upload_bytes,
    )
    imported_at = datetime.now(UTC)
    with handle:
        # Before the file is stored: a file that is not the one the repository published must not
        # reach the store, where a later reader cannot tell it from a good one. A repository that
        # publishes no digest yields 'unverifiable', which is a recorded state and not a failure.
        try:
            checksum_state = compare(
                digests,
                published_sha256=body.published_sha256,
                published_md5=body.published_md5,
            )
        except ConnectorError as error:
            raise _refused(error) from None
        csv = await receive_csv(
            filename,
            handle,
            store,
            uuid4(),
            project_id,
            dataset_id,
            settings.dataset_max_upload_bytes,
            data,
        )
    csv = dataclasses.replace(
        csv,
        source_type="public",
        source_details={
            "source": body.source,
            "record_id": body.record_id,
            "doi": body.doi,
            "source_url": body.source_url,
            "license": body.license,
            "citation": body.citation,
            "file_url": body.file_url,
            "imported_at": imported_at.isoformat().replace("+00:00", "Z"),
            # The provenance of the bytes that arrived: which class the terms fell in, whether the
            # download could be held to a published digest, and that digest itself so the
            # comparison can be repeated by anyone later.
            "licence_class": licence_class,
            "checksum_state": checksum_state,
            "published_sha256": body.published_sha256,
            "published_md5": body.published_md5,
            # Who asserted that unrecorded terms allow redistribution, and when. Recorded per
            # version, beside the licence it concerns: one confirmation must not silently cover a
            # later dataset whose unknown licence is a different one.
            **(
                {
                    "licence_confirmed_by": str(creator_id),
                    "licence_confirmed_at": imported_at.isoformat().replace("+00:00", "Z"),
                }
                if licence_class == "unknown"
                else {}
            ),
        },
        audit_details={
            "run_id": str(run_id),
            "source": body.source,
            "record_id": body.record_id,
            "file_url": body.file_url,
        },
    )
    creator = await db.get(User, creator_id)
    # The run's creator owns the dataset, as when they upload it. An engine callback has no
    # session of its own, and the dataset code reads only the user.
    principal = Principal(user=creator, session=None, raw_secret="")

    async def attach(dataset: Dataset, version: DatasetVersion) -> None:
        """Under the project lock, so two imports for one run cannot both win."""
        locked = await db.scalar(
            select(ResearchRun)
            .where(ResearchRun.id == run_id)
            .with_for_update()
            .execution_options(populate_existing=True)
        )
        current = await db.scalar(
            select(StageRun)
            .where(StageRun.id == stage_run_id)
            .with_for_update()
            .execution_options(populate_existing=True)
        )
        if current.status in CLOSED_STAGE_STATUSES:
            raise APIError(409, "STAGE_CLOSED", "Stage run is closed")
        _require_no_dataset(locked)
        locked.dataset_version_id = version.id
        append_run_event(
            db,
            locked,
            current,
            "dataset.imported",
            {
                "dataset_id": str(dataset.id),
                "dataset_version_id": str(version.id),
                "source": body.source,
                "record_id": body.record_id,
                "filename": csv.filename,
                "size_bytes": csv.stored.size_bytes,
            },
            actor="system",
        )
        record_audit(
            db,
            actor_user_id=None,
            action="run.dataset_imported",
            resource_type="run",
            resource_id=run_id,
            project_id=project_id,
            request_id=getattr(request.state, "request_id", None),
            details={
                "dataset_id": str(dataset.id),
                "dataset_version_id": str(version.id),
                "source": body.source,
                "record_id": body.record_id,
            },
        )

    _, version, _ = await create_dataset_with_version(
        db,
        store,
        project_id=project_id,
        principal=principal,
        dataset_id=dataset_id,
        name=name,
        description=body.citation[:MAX_DESCRIPTION_LENGTH] if body.citation else None,
        csv=csv,
        request_id=getattr(request.state, "request_id", None),
        attach=attach,
    )
    return dataset_ref(request.app.state, engine_key, version, primary=True)
