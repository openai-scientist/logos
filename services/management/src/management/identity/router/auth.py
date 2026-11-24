import logging
from datetime import UTC, datetime, timedelta

from fastapi import APIRouter, BackgroundTasks, Depends, File, Request, Response, UploadFile
from sqlalchemy import delete, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.service import lock_user
from management.audit.service import record_audit
from management.connections.models import GoogleConnectionGrant
from management.core.config import Settings
from management.core.errors import APIError
from management.core.responses import ApiResponse, ErrorResponse, ok
from management.core.sessions import (
    Principal,
    clear_session_cookie,
    csrf_for_principal,
    email_local_part,
    ensure_recent_auth,
    get_principal,
    last_authenticated_at,
    normalize_email,
    require_active_csrf,
    require_csrf,
    require_origin,
)
from management.core.urls import api_prefix
from management.db.session import get_db
from management.identity.avatars import (
    AVATAR_UPLOAD_ERRORS,
    remove_avatar,
    replace_avatar,
)
from management.identity.models import (
    AuthSession,
    EmailOtp,
    TenantMembership,
    User,
    UserPlatformRole,
    UserStatus,
)
from management.identity.one_time_codes import (
    OtpPurpose,
    check_code,
    consume_sign_in_link,
    issue_code,
    issue_sign_in,
    sign_in_link_owner,
)
from management.identity.schemas.auth import (
    CsrfToken,
    CurrentUser,
    EmailCodeSignIn,
    EmailRequest,
    MembershipSummary,
    ProfileUpdate,
    ReauthCode,
    ReauthResult,
    SessionResult,
    SignInLink,
    SignInLinkInfo,
    UserProfile,
    VerificationPending,
)
from management.identity.service import (
    _active_platform_admin_count,
    _fail_after_commit,
    _find_user,
    _invalid_code,
    _lock_platform_admin_set,
    _pending,
    _send_code,
    _session_details,
    _user_profile,
    masked_email,
    may_sign_up,
    record_profile_update,
    start_session,
)
from management.infra.email_sender import EmailSender, get_email_sender
from management.infra.file_store import FileStore, get_file_store
from management.projects.models import (
    Notification,
    NotificationEmail,
    NotificationPreference,
    Project,
    ProjectMembership,
)
from management.runners.models import Runner

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/auth", tags=["authentication"])


SESSION_REQUIRED = {
    401: {
        "model": ErrorResponse,
        "description": "The Platform session is missing, expired, revoked, or suspended",
    },
}


SIGN_IN_ERRORS = {
    403: {
        "model": ErrorResponse,
        "description": (
            "Origin is not allowed, the user is suspended, or the email is not verified yet"
        ),
    },
    413: {
        "model": ErrorResponse,
        "description": "The request body exceeds the configured maximum size",
    },
    429: {
        "model": ErrorResponse,
        "description": "The per-instance sign-in rate limit was exceeded",
        "headers": {
            "Retry-After": {
                "description": "Seconds to wait before retrying",
                "schema": {"type": "integer"},
            }
        },
    },
}


CSRF_ERRORS = {
    **SESSION_REQUIRED,
    403: {
        "model": ErrorResponse,
        "description": "Origin is not allowed or the CSRF token is invalid",
    },
}


CODE_ERRORS = {
    400: {
        "model": ErrorResponse,
        "description": (
            "`OTP_INVALID`: the code or link is wrong, expired, used, spent after too many "
            "checks or locked, or the account is suspended. One answer for all of them."
        ),
    },
    403: {"model": ErrorResponse, "description": "Origin is not allowed"},
    413: SIGN_IN_ERRORS[413],
    429: {**SIGN_IN_ERRORS[429], "description": "The per-instance code rate limit was exceeded"},
}


async def _signed_in_by_email(
    db: AsyncSession, request: Request, response: Response, settings: Settings, user: User
) -> SessionResult:
    """Start a session for a user who just proved the inbox with a code or a link."""
    if user.email_verified_at is None:
        user.email_verified_at = datetime.now(UTC)
        record_audit(
            db,
            actor_user_id=user.id,
            action="user.email_verified",
            resource_type="user",
            resource_id=user.id,
            request_id=getattr(request.state, "request_id", None),
        )
    return await start_session(db, response, settings, user)


@router.post(
    "/email/start",
    response_model=ApiResponse[VerificationPending],
    summary="Email a sign-in code and link",
    description=(
        "Sends a 6-digit code and a sign-in link to the address. An address without an "
        "account gets one, signed in as soon as the code or link is used. Always answers "
        "the same, whatever the address: nothing is sent to a suspended account, or while "
        "the last code is younger than `resend_after_seconds`, and then the earlier code "
        "and link keep working."
    ),
    responses={key: CODE_ERRORS[key] for key in (403, 413, 429)},
)
async def start_email_sign_in(
    body: EmailRequest,
    request: Request,
    background: BackgroundTasks,
    _: None = Depends(require_origin),
    db: AsyncSession = Depends(get_db, scope="function"),
    sender: EmailSender = Depends(get_email_sender),
) -> ApiResponse[VerificationPending]:
    settings: Settings = request.app.state.settings
    answer = ok(_pending(settings, body.email), "If the address can sign in, a code is on its way")
    user = await _find_user(db, body.email)
    if user is None:
        if not await may_sign_up(db, body.email):
            return answer  # no account and no code; the answer is the same for every address
        user = User(
            email=body.email,
            email_normalized=normalize_email(body.email),
            display_name=email_local_part(body.email),
            status=UserStatus.ACTIVE,
        )
        try:
            async with db.begin_nested():
                db.add(user)
                await db.flush()
        except IntegrityError:
            # Someone started with the same email between the check and the insert.
            user = await _find_user(db, body.email)
            if user is None:
                return answer
        else:
            record_audit(
                db,
                actor_user_id=user.id,
                action="user.registered",
                resource_type="user",
                resource_id=user.id,
                request_id=getattr(request.state, "request_id", None),
                details={"status": UserStatus.ACTIVE, "method": "email"},
            )
    user = await lock_user(db, user.id)
    if user.status == UserStatus.SUSPENDED:
        return answer
    issued = await issue_sign_in(db, settings, user)
    if issued is None:
        return answer
    code, link_token = issued
    await _send_code(db, background, sender, settings, user, OtpPurpose.SIGN_IN, code, link_token)
    return answer


@router.post(
    "/email/verify",
    response_model=ApiResponse[SessionResult],
    summary="Sign in with the emailed code",
    description=(
        "Starts a session and verifies the email the first time. The link sent with the "
        "code stops working. `user.onboarded` false means the app should ask for a name."
    ),
    responses=CODE_ERRORS,
)
async def verify_email_code(
    body: EmailCodeSignIn,
    request: Request,
    response: Response,
    _: None = Depends(require_origin),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[SessionResult]:
    settings: Settings = request.app.state.settings
    user = await _find_user(db, body.email)
    if user is None:
        raise _invalid_code()
    user = await lock_user(db, user.id)
    if user.status == UserStatus.SUSPENDED:
        raise _invalid_code()
    if not await check_code(db, settings, user, OtpPurpose.SIGN_IN, body.code):
        await _fail_after_commit(db, _invalid_code())
    return ok(await _signed_in_by_email(db, request, response, settings, user), "Signed in")


@router.post(
    "/email/link-info",
    response_model=ApiResponse[SignInLinkInfo],
    summary="Show whom a sign-in link signs in",
    description=(
        "Changes nothing. The app shows the partly hidden address and asks the user to "
        "confirm before calling `email/verify-link`."
    ),
    responses=CODE_ERRORS,
)
async def sign_in_link_info(
    body: SignInLink,
    _: None = Depends(require_origin),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[SignInLinkInfo]:
    owner_id = await sign_in_link_owner(db, body.token)
    user = await db.get(User, owner_id) if owner_id else None
    if user is None or user.status == UserStatus.SUSPENDED:
        raise _invalid_code()
    return ok(SignInLinkInfo(email=masked_email(user.email)), "Link works")


@router.post(
    "/email/verify-link",
    response_model=ApiResponse[SessionResult],
    summary="Sign in with the emailed link",
    description=(
        "Same as `email/verify`, with the token from the link instead of the code. The "
        "code sent with it stops working."
    ),
    responses=CODE_ERRORS,
)
async def verify_sign_in_link(
    body: SignInLink,
    request: Request,
    response: Response,
    _: None = Depends(require_origin),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[SessionResult]:
    settings: Settings = request.app.state.settings
    owner_id = await sign_in_link_owner(db, body.token)
    if owner_id is None:
        raise _invalid_code()
    user = await lock_user(db, owner_id)
    if user.status == UserStatus.SUSPENDED or not await consume_sign_in_link(db, user, body.token):
        raise _invalid_code()
    return ok(await _signed_in_by_email(db, request, response, settings, user), "Signed in")


@router.get(
    "/me",
    response_model=ApiResponse[CurrentUser],
    summary="Get the signed-in user and current session",
    description=(
        "Use after a page reload to restore the signed-in user, role, session expiry, "
        "and the projects to show in the menu."
    ),
    responses=SESSION_REQUIRED,
)
async def me(
    principal: Principal = Depends(get_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
    prefix: str = Depends(api_prefix),
) -> ApiResponse[CurrentUser]:
    rows = await db.execute(
        select(Project, ProjectMembership.role_code)
        .join(ProjectMembership, ProjectMembership.project_id == Project.id)
        .where(ProjectMembership.user_id == principal.user.id, ProjectMembership.status == "active")
        .order_by(Project.created_at.desc(), Project.id)
    )
    return ok(
        CurrentUser(
            user=await _user_profile(db, principal.user, prefix),
            session=_session_details(principal.session),
            memberships=[
                MembershipSummary(
                    project_id=str(project.id),
                    project_name=project.name,
                    role=role,
                    archived=project.archived_at is not None,
                )
                for project, role in rows
            ],
        )
    )


@router.patch(
    "/me",
    response_model=ApiResponse[UserProfile],
    summary="Edit your own profile",
    description="Changes your display name. The email cannot be changed.",
    responses=CSRF_ERRORS,
)
async def update_my_profile(
    body: ProfileUpdate,
    request: Request,
    db: AsyncSession = Depends(get_db, scope="function"),
    principal: Principal = Depends(require_csrf),
    prefix: str = Depends(api_prefix),
) -> ApiResponse[UserProfile]:
    user = principal.user
    record_profile_update(
        db, request, actor_user_id=user.id, user=user, display_name=body.display_name
    )
    if user.onboarded_at is None:
        user.onboarded_at = datetime.now(UTC)
    return ok(await _user_profile(db, user, prefix), "Profile updated")


@router.post(
    "/me/avatar",
    response_model=ApiResponse[UserProfile],
    summary="Upload or replace your picture",
    description=(
        "Send a multipart form with one `file`: a PNG, JPEG or WebP image. The image is "
        "stored as it is uploaded, so crop and re-encode it in the browser first."
    ),
    responses={**CSRF_ERRORS, **AVATAR_UPLOAD_ERRORS},
)
async def upload_my_avatar(
    request: Request,
    file: UploadFile = File(description="A PNG, JPEG or WebP image"),
    db: AsyncSession = Depends(get_db, scope="function"),
    principal: Principal = Depends(require_csrf),
    store: FileStore = Depends(get_file_store),
    prefix: str = Depends(api_prefix),
) -> ApiResponse[UserProfile]:
    user = await replace_avatar(
        db,
        store,
        request,
        actor_user_id=principal.user.id,
        user_id=principal.user.id,
        upload=file,
    )
    return ok(await _user_profile(db, user, prefix), "Picture updated")


@router.delete(
    "/me/avatar",
    response_model=ApiResponse[UserProfile],
    summary="Remove your picture",
    responses=CSRF_ERRORS,
)
async def delete_my_avatar(
    request: Request,
    db: AsyncSession = Depends(get_db, scope="function"),
    principal: Principal = Depends(require_csrf),
    store: FileStore = Depends(get_file_store),
    prefix: str = Depends(api_prefix),
) -> ApiResponse[UserProfile]:
    user = await remove_avatar(
        db, store, request, actor_user_id=principal.user.id, user_id=principal.user.id
    )
    return ok(await _user_profile(db, user, prefix), "Picture removed")


@router.delete(
    "/me",
    response_model=ApiResponse[None],
    summary="Delete your account",
    description=(
        "Erases your email, name, picture and Google link, ends every session and removes you "
        "from the projects you joined. What you added to other people's projects stays there "
        "under 'Deleted user'. It cannot be undone. Refused with `ACCOUNT_OWNS_PROJECTS` while "
        "you own a project: delete it or hand it over first. Requires the X-CSRF-Token header."
    ),
    responses={
        **CSRF_ERRORS,
        409: {
            "model": ErrorResponse,
            "description": (
                "`ACCOUNT_OWNS_PROJECTS`: delete or hand over your projects first. "
                "`LAST_PLATFORM_ADMIN`: the last active Platform Admin cannot leave."
            ),
        },
    },
)
async def delete_my_account(
    request: Request,
    response: Response,
    db: AsyncSession = Depends(get_db, scope="function"),
    principal: Principal = Depends(require_csrf),
    store: FileStore = Depends(get_file_store),
) -> ApiResponse[None]:
    ensure_recent_auth(request, principal)
    await _lock_platform_admin_set(db)
    user = await lock_user(db, principal.user.id)
    owned = await db.scalar(select(Project.id).where(Project.owner_user_id == user.id).limit(1))
    if owned is not None:
        raise APIError(
            409,
            "ACCOUNT_OWNS_PROJECTS",
            "You still own a project. Delete the project or hand it over to another member, "
            "then delete your account.",
        )
    if (
        await db.get(UserPlatformRole, user.id) is not None
        and await _active_platform_admin_count(db) <= 1
    ):
        raise APIError(
            409,
            "LAST_PLATFORM_ADMIN",
            "You are the last active Platform Admin. Make another user an admin first.",
        )
    avatar_key = user.avatar_storage_key
    db.expunge(principal.session)  # its row goes below; a pending touch of it would fail
    for statement in (
        delete(AuthSession).where(AuthSession.user_id == user.id),
        delete(EmailOtp).where(EmailOtp.user_id == user.id),
        delete(UserPlatformRole).where(UserPlatformRole.user_id == user.id),
        delete(GoogleConnectionGrant).where(GoogleConnectionGrant.user_id == user.id),
        delete(ProjectMembership).where(ProjectMembership.user_id == user.id),
        update(TenantMembership)
        .where(TenantMembership.user_id == user.id, TenantMembership.status == "active")
        .values(status="ended", ended_at=datetime.now(UTC)),
        delete(Notification).where(Notification.recipient_user_id == user.id),
        delete(NotificationEmail).where(NotificationEmail.recipient_user_id == user.id),
        delete(NotificationPreference).where(NotificationPreference.user_id == user.id),
    ):
        await db.execute(statement.execution_options(synchronize_session=False))
    # A runner the user registered must stop working with the account.
    await db.execute(
        update(Runner)
        .where(Runner.created_by_user_id == user.id, Runner.revoked_at.is_(None))
        .values(revoked_at=datetime.now(UTC))
        .execution_options(synchronize_session=False)
    )
    # The row stays so that what the user made in other people's projects, and the audit log,
    # keep pointing at an id. Nothing that names the person stays on it.
    anonymous = f"deleted-{user.id.hex}@deleted.invalid"
    user.email = user.email_normalized = anonymous
    user.display_name = "Deleted user"
    user.status = UserStatus.SUSPENDED
    user.google_subject = None
    user.email_verified_at = user.onboarded_at = user.last_login_at = user.invite_sent_at = None
    user.avatar_storage_key = user.avatar_content_type = None
    record_audit(
        db,
        actor_user_id=user.id,
        action="user.deleted",
        resource_type="user",
        resource_id=user.id,
        request_id=getattr(request.state, "request_id", None),
    )
    await db.commit()
    if avatar_key:
        try:
            await store.delete(avatar_key)
        except Exception:
            logger.warning("avatar file was not removed", exc_info=True)
    clear_session_cookie(response, request.app.state.settings)
    return ok(None, "Account deleted")


@router.get(
    "/csrf-token",
    response_model=ApiResponse[CsrfToken],
    summary="Get the CSRF token for the current session",
    description="Send the token in the X-CSRF-Token header on every mutating request.",
    responses=SESSION_REQUIRED,
)
async def get_csrf_token(
    request: Request,
    principal: Principal = Depends(get_principal),
) -> ApiResponse[CsrfToken]:
    return ok(CsrfToken(csrf_token=csrf_for_principal(principal, request.app.state.settings)))


@router.post(
    "/logout",
    response_model=ApiResponse[None],
    summary="Sign out of the current session",
    description=(
        "Revokes the current Platform session and clears its cookie. Requires the "
        "X-CSRF-Token header."
    ),
    responses=CSRF_ERRORS,
)
async def logout(
    request: Request,
    response: Response,
    db: AsyncSession = Depends(get_db, scope="function"),
    principal: Principal = Depends(require_csrf),
) -> ApiResponse[None]:
    principal.session.revoked_at = datetime.now(UTC)
    clear_session_cookie(response, request.app.state.settings)
    await db.flush()
    return ok(None, "Signed out")


@router.post(
    "/reauth/start",
    response_model=ApiResponse[VerificationPending],
    summary="Ask for a code to confirm it is you before a sensitive action",
    description="Emails a code to the signed-in person. Send it to `reauth/verify`.",
)
async def start_reauth(
    request: Request,
    background: BackgroundTasks,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
    sender: EmailSender = Depends(get_email_sender),
) -> ApiResponse[VerificationPending]:
    settings: Settings = request.app.state.settings
    user = await lock_user(db, principal.user.id)
    answer = ok(_pending(settings, user.email), "A code is on its way")
    code = await issue_code(db, settings, user, OtpPurpose.REAUTH)
    if code is not None:
        await _send_code(db, background, sender, settings, user, OtpPurpose.REAUTH, code)
    return answer


@router.post(
    "/reauth/verify",
    response_model=ApiResponse[ReauthResult],
    summary="Confirm it is you with the emailed code",
    description="Sensitive actions then need no new code until `valid_until`.",
    responses=CODE_ERRORS,
)
async def verify_reauth(
    body: ReauthCode,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[ReauthResult]:
    settings: Settings = request.app.state.settings
    user = await lock_user(db, principal.user.id)
    if not await check_code(db, settings, user, OtpPurpose.REAUTH, body.code):
        await _fail_after_commit(db, _invalid_code())
    principal.session.reauthenticated_at = datetime.now(UTC)
    record_audit(
        db,
        actor_user_id=user.id,
        action="session.reauthenticated",
        resource_type="session",
        resource_id=principal.session.id,
        request_id=getattr(request.state, "request_id", None),
    )
    await db.flush()
    until = last_authenticated_at(principal.session) + timedelta(
        seconds=settings.reauth_window_seconds
    )
    return ok(ReauthResult(valid_until=until), "Confirmed")


@router.post(
    "/logout-all",
    response_model=ApiResponse[None],
    summary="Sign out of every session of the current user",
    description=(
        "Revokes all Platform sessions of the signed-in user, including other browsers "
        "and devices. Use after a lost device. Requires the "
        "X-CSRF-Token header."
    ),
    responses=CSRF_ERRORS,
)
async def logout_all(
    request: Request,
    response: Response,
    db: AsyncSession = Depends(get_db, scope="function"),
    principal: Principal = Depends(require_csrf),
) -> ApiResponse[None]:
    await db.execute(
        update(AuthSession)
        .where(AuthSession.user_id == principal.user.id, AuthSession.revoked_at.is_(None))
        .values(revoked_at=datetime.now(UTC))
    )
    clear_session_cookie(response, request.app.state.settings)
    return ok(None, "Signed out of all sessions")
