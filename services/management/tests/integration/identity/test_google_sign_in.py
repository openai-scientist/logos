import logging
from dataclasses import replace
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
from sqlalchemy import func, select, update

from management.audit.models import AuditEvent
from management.identity.google_oauth import (
    GoogleIdentity,
    GoogleOAuth,
)
from management.identity.models import User, UserStatus
from tests.helpers.harness import APP_URL, GOOGLE_CLIENT_ID, Harness
from tests.helpers.identity import (
    AUTH,
    CLIENT_SECRET,
    DAT,
    GOOGLE_EMAIL,
    cookies_set,
    login,
    user_row,
)

REDIRECT_URI = "http://localhost:8080/api/v1/auth/google/callback"
SIGN_IN_CODE = "one-use-code-that-must-never-be-logged"
STATE_COOKIE = "platform_google_state"
SESSION_COOKIE = "platform_session"


def google(handler) -> GoogleOAuth:
    return GoogleOAuth(
        GOOGLE_CLIENT_ID, CLIENT_SECRET, REDIRECT_URI, transport=httpx.MockTransport(handler)
    )


async def google_sign_in(harness: Harness, client, who: GoogleIdentity | None):
    """Go to Google and come back as `who`; None is a code Google does not accept."""
    harness.google.identity = who
    started = await client.get(f"{AUTH}/google/start")
    assert started.status_code == 302, started.text
    state = parse_qs(urlsplit(started.headers["location"]).query)["state"][0]
    return await client.get(
        f"{AUTH}/google/callback", params={"code": SIGN_IN_CODE, "state": state}
    )


def signed_in(response) -> bool:
    return (
        response.status_code == 302
        and response.headers["location"] == f"{APP_URL}/"
        and SESSION_COOKIE in cookies_set(response)
    )


def refused(response, error: str) -> bool:
    return (
        response.status_code == 302
        and response.headers["location"] == f"{APP_URL}/auth/login?error={error}"
        and SESSION_COOKIE not in cookies_set(response)
        # The state is spent, whatever the reason for the refusal.
        and "Max-Age=0" in cookies_set(response)[STATE_COOKIE]
    )


async def user_count(harness: Harness) -> int:
    async with harness.factory() as db:
        return await db.scalar(select(func.count()).select_from(User))


async def suspend(harness: Harness, email: str) -> None:
    async with harness.factory() as db:
        await db.execute(
            update(User).where(User.email_normalized == email).values(status=UserStatus.SUSPENDED)
        )
        await db.commit()


@pytest.mark.asyncio
async def test_start_sends_the_browser_to_google_with_a_state_cookie(
    google_harness: Harness,
) -> None:
    async with google_harness.client() as client:
        first = await client.get(f"{AUTH}/google/start")
        second = await client.get(f"{AUTH}/google/start")
    assert first.status_code == 302
    location = urlsplit(first.headers["location"])
    assert location.netloc == "accounts.google.com"
    state = parse_qs(location.query)["state"][0]
    assert len(state) >= 43
    cookie = cookies_set(first)[STATE_COOKIE]
    assert cookie.startswith(f"{STATE_COOKIE}={state};")
    assert "HttpOnly" in cookie and "SameSite=lax" in cookie and "Max-Age=600" in cookie
    assert state != parse_qs(urlsplit(second.headers["location"]).query)["state"][0]


@pytest.mark.asyncio
async def test_a_new_gmail_address_gets_a_verified_account_and_a_session(
    google_harness: Harness,
) -> None:
    harness = google_harness
    async with harness.client() as client:
        done = await google_sign_in(harness, client, DAT)
        assert signed_in(done), done.headers
        # The state is spent with the request that used it.
        assert "Max-Age=0" in cookies_set(done)[STATE_COOKIE]
        assert harness.google.codes == [SIGN_IN_CODE]
        me = await client.get(f"{AUTH}/me")
        assert me.status_code == 200, me.text
        profile = me.json()["data"]["user"]
        assert (profile["email"], profile["display_name"]) == (GOOGLE_EMAIL, "Dat Ngo")
        assert (profile["email_verified"], profile["onboarded"]) == (True, True)
        assert (await client.get(f"{AUTH}/csrf-token")).status_code == 200
        assert (await user_row(harness, GOOGLE_EMAIL)).google_subject == DAT.subject
        assert harness.emails.sent == []

        # Google knows the account by its ID: a changed address is still the same user,
        # and the address the Platform stored stays.
        moved = replace(DAT, email="dat.new@gmail.com")
        async with harness.client() as later:
            assert signed_in(await google_sign_in(harness, later, moved))
            assert (await later.get(f"{AUTH}/me")).json()["data"]["user"]["email"] == GOOGLE_EMAIL
        assert await user_count(harness) == 1
        assert harness.emails.sent == []
    async with harness.factory() as db:
        actions = (await db.scalars(select(AuditEvent.action))).all()
    assert actions == ["user.registered"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("who", "accepted"),
    [
        (replace(DAT, email="dat@example.edu", hosted_domain="example.edu", name=None), True),
        (replace(DAT, email="Dat@Gmail.com"), True),
        (replace(DAT, email="dat@outlook.com"), False),
        (replace(DAT, email="dat@notgmail.com"), False),
        (replace(DAT, email_verified=False), False),
        (
            replace(
                DAT, email="dat@example.edu", hosted_domain="example.edu", email_verified=False
            ),
            False,
        ),
    ],
    ids=[
        "workspace",
        "gmail-any-case",
        "other-domain",
        "lookalike",
        "unverified",
        "workspace-unverified",
    ],
)
async def test_only_a_verified_address_that_google_manages_is_accepted(
    google_harness: Harness, who: GoogleIdentity, accepted: bool
) -> None:
    harness = google_harness
    async with harness.client() as client:
        done = await google_sign_in(harness, client, who)
        if accepted:
            assert signed_in(done), done.headers
            user = await user_row(harness, who.email.casefold())
            assert user.display_name == (who.name or "dat")
        else:
            assert refused(done, "GOOGLE_EMAIL_NOT_VERIFIED"), done.headers
            assert (await client.get(f"{AUTH}/me")).status_code == 401
            assert await user_count(harness) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("linked", [True, False], ids=["linked", "by-email"])
async def test_a_suspended_user_is_refused_and_nothing_changes(
    google_harness: Harness, linked: bool
) -> None:
    harness = google_harness
    async with harness.client() as client:
        await login(harness, client, uid="dat", email=GOOGLE_EMAIL)
        if linked:
            assert signed_in(await google_sign_in(harness, client, DAT))
        await suspend(harness, GOOGLE_EMAIL)
        before = await user_row(harness, GOOGLE_EMAIL)
        del harness.emails.sent[:]

        async with harness.client() as browser:
            done = await google_sign_in(harness, browser, DAT)
            assert refused(done, "USER_SUSPENDED"), done.headers
            assert (await browser.get(f"{AUTH}/me")).status_code == 401
        after = await user_row(harness, GOOGLE_EMAIL)
        assert after.google_subject == before.google_subject
        assert after.updated_at == before.updated_at
        assert after.last_login_at == before.last_login_at
        assert harness.emails.sent == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fault",
    ["wrong-state", "no-state", "no-cookie", "other-browser", "no-code", "cancelled", "bad-code"],
)
async def test_a_broken_return_from_google_signs_nobody_in(
    google_harness: Harness, fault: str
) -> None:
    harness = google_harness
    harness.google.identity = DAT
    async with harness.client() as client, harness.client() as other:
        started = await client.get(f"{AUTH}/google/start")
        state = parse_qs(urlsplit(started.headers["location"]).query)["state"][0]
        params = {"code": SIGN_IN_CODE, "state": state}
        browser = client
        if fault == "wrong-state":
            params["state"] = "x" * len(state)
        elif fault == "no-state":
            del params["state"]
        elif fault == "no-cookie":
            client.cookies.delete(STATE_COOKIE)
        elif fault == "other-browser":
            # A link made from one browser's sign-in, opened in a browser with its own state.
            await other.get(f"{AUTH}/google/start")
            browser = other
        elif fault == "no-code":
            del params["code"]
        elif fault == "cancelled":
            params = {"error": "access_denied", "state": state}
        else:
            harness.google.identity = None

        done = await browser.get(f"{AUTH}/google/callback", params=params)
        assert refused(done, "GOOGLE_SIGN_IN_FAILED"), done.headers
        assert "Max-Age=0" in cookies_set(done)[STATE_COOKIE]
        assert SIGN_IN_CODE not in done.text and SIGN_IN_CODE not in done.headers["location"]
        assert (await browser.get(f"{AUTH}/me")).status_code == 401
        assert await user_count(harness) == 0
        # Google is asked only once the state proves this browser started the sign-in.
        assert harness.google.codes == ([SIGN_IN_CODE] if fault == "bad-code" else [])


def test_the_access_log_never_shows_the_sign_in_code(google_harness: Harness) -> None:
    line = '%s - "%s %s HTTP/%s" %d'
    record = logging.LogRecord(
        "uvicorn.access",
        logging.INFO,
        __file__,
        0,
        line,
        (
            "127.0.0.1:5000",
            "GET",
            f"{AUTH}/google/callback?code={SIGN_IN_CODE}&state=s",
            "1.1",
            302,
        ),
        None,
    )
    other = logging.LogRecord(
        "uvicorn.access",
        logging.INFO,
        __file__,
        0,
        line,
        ("127.0.0.1:5000", "GET", "/api/v1/projects?search=code", "1.1", 200),
        None,
    )
    slashed = logging.LogRecord(
        "uvicorn.access",
        logging.INFO,
        __file__,
        0,
        line,
        ("127.0.0.1:5000", "GET", f"{AUTH}/google/callback/?code={SIGN_IN_CODE}", "1.1", 307),
        None,
    )
    access = logging.getLogger("uvicorn.access")
    assert access.filter(record) and access.filter(other) and access.filter(slashed)
    assert SIGN_IN_CODE not in slashed.getMessage()
    assert record.getMessage() == f'127.0.0.1:5000 - "GET {AUTH}/google/callback HTTP/1.1" 302'
    assert other.getMessage().endswith('"GET /api/v1/projects?search=code HTTP/1.1" 200')


PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
JPEG = b"\xff\xd8\xff" + b"\x00" * 32


@pytest.mark.asyncio
async def test_a_new_google_address_outside_the_allowed_domains_gets_no_account(
    google_harness: Harness,
) -> None:
    harness = google_harness
    async with harness.client() as laptop:  # an account made before the domain list existed
        await login(harness, laptop, uid="old", email="old.user@gmail.com")
    await harness.set_platform(allowed_signup_domains=["uni.edu"])
    before = await user_count(harness)
    async with harness.client() as client:
        done = await google_sign_in(harness, client, DAT)
        assert refused(done, "SIGN_UP_NOT_ALLOWED"), done.headers
    assert await user_count(harness) == before

    # An allowed domain signs up; an account that exists signs in whatever its domain.
    campus = replace(DAT, email="dat@uni.edu", hosted_domain="uni.edu", subject="uni-subject")
    async with harness.client() as client:
        assert signed_in(await google_sign_in(harness, client, campus))
    old = replace(DAT, email="old.user@gmail.com", subject="old-subject")
    async with harness.client() as client:
        assert signed_in(await google_sign_in(harness, client, old))
