"""Routes for Local Node sign-in, devices and project connections.

Web (session cookie): consent to a sign-in, list and remove one's devices.
Node (no cookie): exchange the code or a refresh token, sign out, read the account and its
projects, connect or disconnect a project.
"""

from datetime import UTC, datetime
from typing import Annotated, Literal
from urllib.parse import urlencode
from uuid import UUID

from fastapi import APIRouter, Depends, Query, Request, Response
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, StringConstraints
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.service import ensure_writable_project, get_project_membership
from management.audit.service import record_audit
from management.core.errors import APIError
from management.core.responses import ApiResponse, ok
from management.core.security import token_digest
from management.core.sessions import Principal, require_active_csrf, require_active_principal
from management.core.urls import api_prefix, avatar_version
from management.db.session import get_db
from management.identity.avatars import serve_avatar
from management.identity.models import User
from management.infra.file_store import FileStore, get_file_store
from management.node_auth import service
from management.node_auth.models import NodeDevice
from management.projects.models import Project, ProjectMembership
from management.runners.models import Runner
from management.runners.service import new_runner_token

web = APIRouter(prefix="/node-auth", tags=["local-node"])
devices = APIRouter(prefix="/users/me/node-devices", tags=["local-node"])

Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=160)]


# ----------------------------------------------------------------------------------------------
# Schemas
# ----------------------------------------------------------------------------------------------


class NodeAuthConfig(BaseModel):
    client_id: str
    authorize_url: str


class AuthorizeRequest(BaseModel, extra="forbid"):
    client_id: str
    redirect_uri: Annotated[str, StringConstraints(max_length=64)]
    code_challenge: Annotated[str, StringConstraints(max_length=64)]
    code_challenge_method: str
    state: Annotated[str, StringConstraints(max_length=128)]
    device_name: Name


class AuthorizeResult(BaseModel):
    redirect_to: str


class LedgerHead(BaseModel):
    sequence: Annotated[int, Field(ge=0)]
    entry_hash: Annotated[str, StringConstraints(pattern=r"^(genesis|[0-9a-f]{64})$")]


class DeviceIdentity(BaseModel, extra="forbid"):
    node_id: Annotated[str, StringConstraints(pattern=r"^[0-9a-f-]{36}$")]
    public_key: Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
    name: Name
    node_version: Annotated[str, StringConstraints(min_length=1, max_length=64)]
    ledger_head: LedgerHead


class TokenRequest(BaseModel, extra="forbid"):
    grant_type: Literal["authorization_code", "refresh_token"]
    code: Annotated[str, StringConstraints(max_length=200)] | None = None
    code_verifier: Annotated[str, StringConstraints(max_length=128)] | None = None
    redirect_uri: Annotated[str, StringConstraints(max_length=64)] | None = None
    refresh_token: Annotated[str, StringConstraints(max_length=200)] | None = None
    device: DeviceIdentity | None = None


class NodeUser(BaseModel):
    id: str
    email: str
    display_name: str | None
    # Relative to the API origin, served by `/node-auth/account/avatar`; None without a picture.
    avatar_url: str | None = None


class TokenResponse(BaseModel):
    access_token: str
    refresh_token: str
    token_type: Literal["Bearer"] = "Bearer"
    expires_in: int
    device_id: str
    user: NodeUser


class ProjectConnection(BaseModel):
    runner_id: str
    approval: Literal["approved", "pending"]


class NodeProject(BaseModel):
    id: str
    name: str
    role: str
    connection: ProjectConnection | None


class NodeDeviceItem(BaseModel):
    id: str
    name: str
    node_version: str
    created_at: datetime
    last_seen_at: datetime | None
    revoked: bool
    projects: list[str]


class NodeAccount(BaseModel):
    user: NodeUser
    device: NodeDeviceItem
    projects: list[NodeProject]


# ----------------------------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------------------------


def _user(user: User, prefix: str) -> NodeUser:
    key = user.avatar_storage_key
    return NodeUser(
        id=str(user.id),
        email=user.email,
        display_name=user.display_name,
        avatar_url=f"{prefix}/node-auth/account/avatar?v={avatar_version(key)}" if key else None,
    )


def _bearer(request: Request) -> str:
    scheme, _, token = request.headers.get("Authorization", "").partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        raise APIError(401, "TOKEN_INVALID", "Sign in to the Local Node again")
    return token.strip()


async def require_device(request: Request, db: AsyncSession = Depends(get_db)) -> NodeDevice:
    device = await service.device_for_access_token(db, _bearer(request))
    if device is None:
        raise APIError(401, "TOKEN_INVALID", "Sign in to the Local Node again")
    device.last_seen_at = datetime.now(UTC)
    return device


async def _device_item(db: AsyncSession, device: NodeDevice) -> NodeDeviceItem:
    runners = await service.connected_runners(db, device.id, approved_only=False)
    return NodeDeviceItem(
        id=str(device.id),
        name=device.name,
        node_version=device.node_version,
        created_at=device.created_at,
        last_seen_at=device.last_seen_at,
        revoked=device.revoked_at is not None,
        projects=[str(r.project_id) for r in runners],
    )


async def _account(db: AsyncSession, device: NodeDevice, prefix: str) -> NodeAccount:
    user = await db.get(User, device.user_id)
    if user is None or user.status != "active":
        raise APIError(401, "DEVICE_REVOKED", "This account can no longer sign in")
    rows = await db.execute(
        select(Project, ProjectMembership.role_code)
        .join(ProjectMembership, ProjectMembership.project_id == Project.id)
        .where(
            ProjectMembership.user_id == user.id,
            ProjectMembership.status == "active",
            ProjectMembership.role_code.in_(("project_manager", "researcher")),
            Project.archived_at.is_(None),
        )
        .order_by(Project.name)
    )
    runners = {
        r.project_id: r for r in await service.connected_runners(db, device.id, approved_only=False)
    }
    projects = []
    for project, role in rows.all():
        runner = runners.get(project.id)
        projects.append(
            NodeProject(
                id=str(project.id),
                name=project.name,
                role=role,
                connection=ProjectConnection(runner_id=str(runner.id), approval=runner.approval)
                if runner
                else None,
            )
        )
    return NodeAccount(
        user=_user(user, prefix), device=await _device_item(db, device), projects=projects
    )


# ----------------------------------------------------------------------------------------------
# Browser side
# ----------------------------------------------------------------------------------------------


@web.get("/config", response_model=ApiResponse[NodeAuthConfig], summary="Local Node sign-in")
async def config(request: Request) -> ApiResponse[NodeAuthConfig]:
    """Where the Local Node sends the browser to sign in. Public."""
    app_url = (request.app.state.settings.app_url or "http://localhost:3000").rstrip("/")
    return ok(
        NodeAuthConfig(client_id=service.CLIENT_ID, authorize_url=f"{app_url}/devices/authorize")
    )


@web.post(
    "/authorize",
    response_model=ApiResponse[AuthorizeResult],
    summary="Approve a Local Node sign-in",
    description=(
        "Called by the web app after the signed-in user approves. Returns the loopback address "
        "the browser goes to, with a one-time code that works for two minutes."
    ),
)
async def authorize(
    body: AuthorizeRequest,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db),
) -> ApiResponse[AuthorizeResult]:
    if body.client_id != service.CLIENT_ID:
        raise APIError(400, "CLIENT_INVALID", "Unknown application")
    service.validate_authorize(
        body.redirect_uri, body.code_challenge, body.code_challenge_method, body.state
    )
    code = service.create_code(
        db, principal.user.id, body.code_challenge, body.redirect_uri, body.device_name
    )
    record_audit(
        db,
        actor_user_id=principal.user.id,
        action="node.sign_in_approved",
        resource_type="user",
        resource_id=principal.user.id,
        request_id=getattr(request.state, "request_id", None),
        details={"device_name": body.device_name},
    )
    query = urlencode({"code": code, "state": body.state})
    return ok(AuthorizeResult(redirect_to=f"{body.redirect_uri}?{query}"))


@devices.get("", response_model=ApiResponse[list[NodeDeviceItem]], summary="My Local Nodes")
async def list_devices(
    principal: Principal = Depends(require_active_principal), db: AsyncSession = Depends(get_db)
) -> ApiResponse[list[NodeDeviceItem]]:
    rows = await db.scalars(
        select(NodeDevice)
        .where(NodeDevice.user_id == principal.user.id)
        .order_by(NodeDevice.created_at.desc())
    )
    return ok([await _device_item(db, device) for device in rows])


@devices.delete("/{device_id}", status_code=204, summary="Remove a Local Node from my account")
async def revoke_device(
    device_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db),
):
    """Signs the device out everywhere and ends all its project connections. Releases it made
    stay readable."""
    device = await db.get(NodeDevice, device_id)
    if device is None or device.user_id != principal.user.id:
        raise APIError(404, "NOT_FOUND", "Device was not found")
    now = datetime.now(UTC)
    if device.revoked_at is None:
        device.revoked_at = now
        await service.revoke_device_tokens(db, device.id)
        await db.execute(
            update(Runner)
            .where(Runner.device_id == device.id, Runner.revoked_at.is_(None))
            .values(revoked_at=now)
        )
        record_audit(
            db,
            actor_user_id=principal.user.id,
            action="node.device_revoked",
            resource_type="node_device",
            resource_id=device.id,
            request_id=getattr(request.state, "request_id", None),
            details={"name": device.name},
        )
    return Response(status_code=204)


# ----------------------------------------------------------------------------------------------
# Node side
# ----------------------------------------------------------------------------------------------


@web.post("/token", response_model=ApiResponse[TokenResponse], summary="Local Node tokens")
async def token(
    body: TokenRequest,
    request: Request,
    db: AsyncSession = Depends(get_db),
    prefix: str = Depends(api_prefix),
) -> ApiResponse[TokenResponse]:
    """`authorization_code` with the PKCE verifier and the device's key registers the device and
    signs it in; `refresh_token` rotates the pair."""
    if body.grant_type == "authorization_code":
        if not (body.code and body.code_verifier and body.redirect_uri and body.device):
            raise service.invalid_grant()
        grant = await service.redeem_code(db, body.code, body.code_verifier, body.redirect_uri)
        user = await db.get(User, grant.user_id)
        if user is None or user.status != "active":
            raise service.invalid_grant()
        device = await service.register_device(
            db,
            user.id,
            node_id=body.device.node_id,
            public_key=body.device.public_key,
            name=grant.device_name,
            node_version=body.device.node_version,
            ledger_hash=body.device.ledger_head.entry_hash,
            ledger_sequence=body.device.ledger_head.sequence,
        )
        issued = service.issue_tokens(db, device.id)
        record_audit(
            db,
            actor_user_id=user.id,
            action="node.signed_in",
            resource_type="node_device",
            resource_id=device.id,
            request_id=getattr(request.state, "request_id", None),
            details={"name": device.name, "node_version": device.node_version},
        )
    else:
        if not body.refresh_token:
            raise service.invalid_grant()
        device, issued = await service.refresh(db, body.refresh_token)
        user = await db.get(User, device.user_id)
        if user is None or user.status != "active":
            raise service.invalid_grant()
    return ok(
        TokenResponse(
            access_token=issued.access_token,
            refresh_token=issued.refresh_token,
            expires_in=issued.expires_in,
            device_id=str(device.id),
            user=_user(user, prefix),
        )
    )


@web.post("/logout", status_code=204, summary="Sign the Local Node out")
async def logout(device: NodeDevice = Depends(require_device), db: AsyncSession = Depends(get_db)):
    """Ends every token of this device. The device and its project connections stay; signing in
    again on it resumes them."""
    await service.revoke_device_tokens(db, device.id)
    return Response(status_code=204)


@web.get("/me", response_model=ApiResponse[NodeAccount], summary="The signed-in Local Node")
async def me(
    device: NodeDevice = Depends(require_device),
    db: AsyncSession = Depends(get_db),
    prefix: str = Depends(api_prefix),
) -> ApiResponse[NodeAccount]:
    """The user, this device and the projects the user may connect it to."""
    return ok(await _account(db, device, prefix))


@web.get(
    "/account/avatar",
    response_class=StreamingResponse,
    summary="The signed-in user's picture",
    responses={404: {"description": "The user has no picture"}},
)
async def avatar(
    v: str | None = Query(default=None, max_length=32),
    device: NodeDevice = Depends(require_device),
    db: AsyncSession = Depends(get_db),
    store: FileStore = Depends(get_file_store),
) -> StreamingResponse:
    """Only the device's own user; there is no user id to choose."""
    return await serve_avatar(db, store, device.user_id, v)


@web.post(
    "/projects/{project_id}/connection",
    response_model=ApiResponse[NodeAccount],
    summary="Connect this Local Node to a project",
)
async def connect(
    project_id: UUID,
    request: Request,
    device: NodeDevice = Depends(require_device),
    db: AsyncSession = Depends(get_db),
    prefix: str = Depends(api_prefix),
) -> ApiResponse[NodeAccount]:
    """Project Manager or Researcher. A Project Manager's device is approved at once; a
    Researcher's waits until a Project Manager approves it in the project's Local Nodes."""
    membership = await get_project_membership(db, device.user_id, project_id)
    if membership is None or membership.role_code == "reviewer":
        raise APIError(403, "ROLE_REQUIRED", "Project Manager or Researcher role is required")
    project = await db.get(Project, project_id)
    if project is None:
        raise APIError(404, "NOT_FOUND", "Project was not found")
    ensure_writable_project(project)
    existing = await db.scalar(
        select(Runner).where(
            Runner.device_id == device.id,
            Runner.project_id == project_id,
            Runner.revoked_at.is_(None),
        )
    )
    if existing is None:
        approval = "approved" if membership.role_code == "project_manager" else "pending"
        runner = Runner(
            project_id=project_id,
            name=device.name,
            # Never used: a device authenticates with its own tokens.
            token_digest=token_digest(new_runner_token()),
            created_by_user_id=device.user_id,
            last_seen_at=datetime.now(UTC),
            public_key=device.public_key,
            node_id=device.node_id,
            node_version=device.node_version,
            ledger_base_hash=device.ledger_base_hash,
            ledger_base_sequence=device.ledger_base_sequence,
            device_id=device.id,
            approval=approval,
        )
        db.add(runner)
        await db.flush()
        record_audit(
            db,
            actor_user_id=device.user_id,
            action="runner.connected",
            resource_type="runner",
            resource_id=runner.id,
            project_id=project_id,
            request_id=getattr(request.state, "request_id", None),
            details={"name": device.name, "approval": approval},
        )
    return ok(await _account(db, device, prefix))


@web.delete(
    "/projects/{project_id}/connection",
    response_model=ApiResponse[NodeAccount],
    summary="Disconnect this Local Node from a project",
)
async def disconnect(
    project_id: UUID,
    request: Request,
    device: NodeDevice = Depends(require_device),
    db: AsyncSession = Depends(get_db),
    prefix: str = Depends(api_prefix),
) -> ApiResponse[NodeAccount]:
    now = datetime.now(UTC)
    runners = await db.scalars(
        select(Runner).where(
            Runner.device_id == device.id,
            Runner.project_id == project_id,
            Runner.revoked_at.is_(None),
        )
    )
    for runner in runners:
        runner.revoked_at = now
        record_audit(
            db,
            actor_user_id=device.user_id,
            action="runner.disconnected",
            resource_type="runner",
            resource_id=runner.id,
            project_id=project_id,
            request_id=getattr(request.state, "request_id", None),
            details={"name": runner.name},
        )
    await db.flush()
    return ok(await _account(db, device, prefix))
