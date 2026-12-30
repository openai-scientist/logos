from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import select

from management.core.errors import APIError
from management.core.sessions import normalize_email
from management.identity.bootstrap_admin import bootstrap_admin
from management.identity.models import AuthSession, User, UserPlatformRole
from tests.helpers.harness import ORIGIN, Harness
from tests.helpers.identity import emailed_code, login, mutation_headers, post, start


@pytest.mark.asyncio
async def test_sign_in_rate_limit_and_request_body_limit(harness: Harness) -> None:
    harness.settings.auth_session_rate_limit = 2
    async with harness.client() as client:
        email = "rate-limit@example.com"
        await start(client, email)
        # Entering the code is counted elsewhere, so it does not use up a sign-in.
        code = emailed_code(harness, email)
        signed_in = await post(client, "email/verify", email=email, code=code)
        assert signed_in.status_code == 200, signed_in.text
        await start(client, email)

        limited = await post(client, "email/start", email=email)
        assert limited.status_code == 429
        assert limited.json()["error"]["code"] == "RATE_LIMITED"
        assert int(limited.headers["retry-after"]) >= 1
        assert limited.headers.get("x-request-id")

        harness.settings.auth_session_rate_limit = 100
        harness.settings.request_max_body_bytes = 1024
        oversized = await post(client, "email/verify", email=email, code="1" * 1100)
        assert oversized.status_code == 413
        assert oversized.json()["error"]["code"] == "REQUEST_BODY_TOO_LARGE"
        assert oversized.headers.get("x-request-id")


@pytest.mark.asyncio
async def test_session_token_is_stored_as_digest_and_admin_bootstrap_is_one_time(
    harness: Harness,
) -> None:
    async with harness.client() as client:
        unauthenticated_profile = await client.get("/api/v1/auth/me")
        assert unauthenticated_profile.status_code == 401

        session = await login(harness, client, uid="first-admin", email="Admin@Example.com")
        raw_cookie = client.cookies.get(harness.settings.session_cookie_name)
        assert raw_cookie
        assert session["user"]["status"] == "active"

        await bootstrap_admin(
            "admin@example.com",
            settings=harness.settings,
            session_factory=harness.factory,
        )
        async with harness.factory() as db:
            user = await db.scalar(
                select(User).where(User.email_normalized == normalize_email("admin@example.com"))
            )
            stored_session = await db.scalar(
                select(AuthSession).where(AuthSession.user_id == user.id)
            )
            role = await db.get(UserPlatformRole, user.id)
        assert user.status == "active"
        assert role.role_code == "platform_admin"
        assert stored_session.token_digest != raw_cookie
        assert len(stored_session.token_digest) == 64

        profile = await client.get("/api/v1/auth/me")
        assert profile.status_code == 200
        current = profile.json()["data"]
        assert current["user"]["email"] == "Admin@example.com"
        assert current["user"]["status"] == "active"
        assert current["user"]["platform_role"] == "platform_admin"
        assert current["session"]["absolute_expires_at"]
        assert current["session"]["idle_expires_at"]
        csrf_response = await client.get("/api/v1/auth/csrf-token")
        assert csrf_response.status_code == 200
        assert csrf_response.json()["data"]["csrf_token"] == session["csrf_token"]
        with pytest.raises(APIError, match="already bootstrapped"):
            await bootstrap_admin(
                "admin@example.com",
                settings=harness.settings,
                session_factory=harness.factory,
            )


@pytest.mark.asyncio
async def test_mutation_requires_csrf_and_the_last_admin_cannot_be_suspended(
    harness: Harness,
) -> None:
    async with harness.client() as client:
        session = await login(harness, client, uid="pa", email="pa@example.com")
        await bootstrap_admin(
            "pa@example.com", settings=harness.settings, session_factory=harness.factory
        )
        user_id = session["user"]["id"]
        response = await client.patch(
            f"/api/v1/users/{user_id}/status",
            json={"status": "suspended"},
            headers={"Origin": ORIGIN},
        )
        assert response.status_code == 403
        assert response.json()["error"]["code"] == "CSRF_INVALID"
        csrf = session["csrf_token"]
        response = await client.patch(
            f"/api/v1/users/{user_id}/status",
            json={"status": "suspended"},
            headers={"Origin": ORIGIN, "X-CSRF-Token": csrf},
        )
        # A Platform Admin cannot suspend the final active Platform Admin.
        assert response.status_code == 409
        assert response.json()["error"]["code"] == "LAST_PLATFORM_ADMIN"


@pytest.mark.asyncio
async def test_a_suspended_account_cannot_use_a_code_it_was_sent(harness: Harness) -> None:
    email = "suspended@example.com"
    async with harness.client() as client:
        await login(harness, client, uid="suspended", email=email)
        await start(client, email)
        code = emailed_code(harness, email)
        async with harness.factory() as db, db.begin():
            (await db.scalar(select(User))).status = "suspended"
        refused = await post(client, "email/verify", email=email, code=code)

    # The same answer as a wrong code: the response does not tell who is suspended.
    assert refused.status_code == 400
    assert refused.json()["error"]["code"] == "OTP_INVALID"


@pytest.mark.asyncio
async def test_logout_all_revokes_every_session_of_the_user(harness: Harness) -> None:
    async with harness.client() as laptop, harness.client() as phone, harness.client() as other:
        session = await login(harness, laptop, uid="multi", email="multi@example.com")
        await login(harness, phone, uid="multi", email="multi@example.com")
        await login(harness, other, uid="bystander", email="bystander@example.com")

        response = await laptop.post(
            "/api/v1/auth/logout-all",
            headers={"Origin": ORIGIN, "X-CSRF-Token": session["csrf_token"]},
        )
        assert response.status_code == 200, response.text
        assert response.json()["data"] is None
        assert (await phone.get("/api/v1/auth/me")).status_code == 401
        assert (await laptop.get("/api/v1/auth/me")).status_code == 401
        assert (await other.get("/api/v1/auth/me")).status_code == 200


@pytest.mark.asyncio
async def test_actions_that_move_authority_or_delete_ask_for_a_recent_sign_in(
    harness: Harness,
) -> None:
    from uuid import uuid4

    from tests.helpers.monitoring import login_admin

    some = str(uuid4())
    project = f"/api/v1/projects/{some}"
    routes = [
        ("PATCH", f"/api/v1/users/{some}/status", {"status": "suspended"}),
        ("PUT", f"/api/v1/users/{some}/platform-role", {"role": "platform_admin"}),
        ("POST", f"/api/v1/admin/tenants/{some}/suspend", None),
        ("POST", f"/api/v1/tenants/{some}/members", {"email": "x@example.com"}),
        ("PUT", f"/api/v1/tenants/{some}/members/{some}/role", {"role": "admin"}),
        ("POST", f"{project}/members", {"email": "x@example.com", "role": "researcher"}),
        ("PUT", f"{project}/members/{some}", {"role": "researcher"}),
        ("DELETE", f"{project}/members/{some}", None),
        ("POST", f"{project}/transfer-ownership", {"new_owner_user_id": some}),
        (
            "POST",
            f"{project}/connections",
            {
                "name": "warehouse",
                "kind": "postgres",
                "config": {"host": "db.example.com", "database": "d", "username": "u"},
                "secret": {"password": "p"},
            },
        ),
        ("POST", f"{project}/connections/{some}/reauthorize", {"grant_id": some}),
        ("PUT", "/api/v1/admin/models/stage", {"provider": "openai_compatible", "model": "m"}),
        ("POST", "/api/v1/admin/models/stage/credentials/revoke", None),
        ("POST", "/api/v1/admin/ledger/purge", None),
        ("DELETE", "/api/v1/auth/me", None),
    ]
    async with harness.client() as client:
        admin = await login_admin(harness, client)
        headers = mutation_headers(admin["csrf_token"])

        async def answers() -> list[str]:
            codes = []
            for method, url, body in routes:
                sent = await client.request(method, url, json=body, headers=headers)
                codes.append(sent.json().get("error", {}).get("code") if sent.content else None)
            return codes

        async def signed_in(minutes_ago: int) -> None:
            async with harness.factory() as db:
                for row in await db.scalars(select(AuthSession)):
                    row.created_at = datetime.now(UTC) - timedelta(minutes=minutes_ago)
                await db.commit()

        await signed_in(10)
        assert await answers() == ["REAUTH_REQUIRED"] * len(routes)
        await signed_in(0)  # the same calls just after a sign-in reach the route itself
        assert "REAUTH_REQUIRED" not in await answers()
