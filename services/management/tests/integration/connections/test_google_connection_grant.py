import logging
from datetime import UTC, datetime

import httpx
import pytest
from sqlalchemy import delete, select, update

from management.connections.google_drive_oauth import (
    GoogleDriveOAuth,
    GoogleGrant,
)
from management.connections.models import GoogleConnectionGrant
from management.infra.secret_box import SecretBox
from tests.helpers.connections import CALLBACK, STATE_COOKIE, start, start_path
from tests.helpers.harness import (
    APP_URL,
    CONNECTION_KEY,
    GOOGLE_CLIENT_ID,
    GOOGLE_CONNECTIONS_REDIRECT_URI,
    Harness,
)
from tests.helpers.identity import CLIENT_SECRET, cookies_set, login, mutation_headers
from tests.helpers.projects import PROJECTS, add_member, create_project

CODE = "one-use-code-that-must-never-be-logged"
REFRESH_TOKEN = "refresh-token-that-must-never-be-logged"
EMAIL = "dat@gmail.com"
GRANT = GoogleGrant(refresh_token=REFRESH_TOKEN, subject="google-sub-1", email=EMAIL)
SESSION_COOKIE = "platform_session"


def google(handler) -> GoogleDriveOAuth:
    return GoogleDriveOAuth(
        GOOGLE_CLIENT_ID,
        CLIENT_SECRET,
        GOOGLE_CONNECTIONS_REDIRECT_URI,
        transport=httpx.MockTransport(handler),
    )


def connections_page(project_id: str) -> str:
    return f"{APP_URL}/projects/{project_id}/connections"


async def grants(harness: Harness) -> list[GoogleConnectionGrant]:
    async with harness.factory() as db:
        found = await db.scalars(
            select(GoogleConnectionGrant).order_by(GoogleConnectionGrant.created_at)
        )
        return list(found)


def stored(grant: GoogleConnectionGrant) -> tuple:
    return (
        grant.id,
        grant.state_hash,
        grant.secret_ciphertext,
        grant.google_subject,
        grant.account_email,
        grant.expires_at,
    )


def refused(response, page: str, error: str) -> bool:
    return (
        response.status_code == 302
        and response.headers["location"] == f"{page}?error={error}"
        # The state is spent, whatever the reason for the refusal.
        and "Max-Age=0" in cookies_set(response)[STATE_COOKIE]
    )


@pytest.mark.asyncio
async def test_start_is_for_those_who_may_create_a_connection(google_harness: Harness) -> None:
    harness = google_harness
    async with (
        harness.client() as owner,
        harness.client() as reviewer,
        harness.client() as researcher,
        harness.client() as outsider,
        harness.client() as visitor,
    ):
        session = await login(harness, owner, uid="owner", email="owner@example.com")
        await login(harness, reviewer, uid="reviewer", email="reviewer@example.com")
        await login(harness, researcher, uid="researcher", email="researcher@example.com")
        await login(harness, outsider, uid="outsider", email="outsider@example.com")
        project = await create_project(owner, session)
        await add_member(owner, session, project["id"], "reviewer@example.com", "reviewer")
        await add_member(owner, session, project["id"], "researcher@example.com", "researcher")
        path = start_path(project["id"])

        for client, status, code in (
            (visitor, 401, "UNAUTHENTICATED"),
            (outsider, 404, "NOT_FOUND"),
            (reviewer, 403, "ROLE_REQUIRED"),
        ):
            response = await client.get(path)
            assert response.status_code == status, response.text
            assert response.json()["error"]["code"] == code
            assert STATE_COOKIE not in cookies_set(response)
        assert await grants(harness) == []

        assert (await researcher.get(path)).status_code == 302
        assert len(await grants(harness)) == 1

        archived = await owner.post(
            f"{PROJECTS}/{project['id']}/archive", headers=mutation_headers(session["csrf_token"])
        )
        assert archived.status_code == 200, archived.text
        response = await owner.get(path)
        assert response.status_code == 409
        assert response.json()["error"]["code"] == "PROJECT_ARCHIVED"
        assert STATE_COOKIE not in cookies_set(response)
        assert len(await grants(harness)) == 1


@pytest.mark.asyncio
async def test_the_return_from_google_stores_the_refresh_token_encrypted(
    google_harness: Harness,
) -> None:
    harness = google_harness
    harness.google_drive.grant = GRANT
    async with harness.client() as client:
        session = await login(harness, client, uid="owner", email="owner@example.com")
        project = await create_project(client, session)
        state = await start(client, project["id"])
        # A `Strict` session cookie does not come back from Google; the state cookie does.
        client.cookies.delete(SESSION_COOKIE)

        done = await client.get(CALLBACK, params={"code": CODE, "state": state})
        (grant,) = await grants(harness)
        assert done.status_code == 302, done.text
        assert done.headers["location"] == (
            f"{connections_page(project['id'])}?google_grant={grant.id}"
        )
        assert "Max-Age=0" in cookies_set(done)[STATE_COOKIE]
        assert SESSION_COOKIE not in cookies_set(done)
        assert harness.google_drive.codes == [CODE]

        assert (grant.google_subject, grant.account_email) == (GRANT.subject, EMAIL)
        assert str(grant.user_id) == session["user"]["id"]
        assert SecretBox(CONNECTION_KEY).open(grant.secret_ciphertext) == {
            "refresh_token": REFRESH_TOKEN
        }
        for value in (*stored(grant), done.headers["location"], done.text):
            assert REFRESH_TOKEN not in str(value) and CODE not in str(value)

        # The state is spent: the same return a second time stores nothing new.
        client.cookies.set(STATE_COOKIE, state)
        again = await client.get(CALLBACK, params={"code": CODE, "state": state})
        assert refused(again, connections_page(project["id"]), "GOOGLE_ACCESS_FAILED")
        assert [stored(item) for item in await grants(harness)] == [stored(grant)]
        assert harness.google_drive.codes == [CODE]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "fault",
    [
        "wrong-state",
        "no-state",
        "no-cookie",
        "other-browser",
        "no-code",
        "cancelled",
        "bad-code",
        "expired",
        "forgotten",
    ],
)
async def test_a_broken_return_from_google_stores_nothing(
    google_harness: Harness, fault: str
) -> None:
    harness = google_harness
    harness.google_drive.grant = GRANT
    async with harness.client() as client, harness.client() as other:
        session = await login(harness, client, uid="owner", email="owner@example.com")
        project = await create_project(client, session)
        state = await start(client, project["id"])
        params = {"code": CODE, "state": state}
        browser = client
        page = connections_page(project["id"])
        if fault == "wrong-state":
            params["state"] = "x" * len(state)
        elif fault == "no-state":
            del params["state"]
        elif fault == "no-cookie":
            client.cookies.delete(STATE_COOKIE)
            # Nothing in the request can be trusted to name the project.
            page = f"{APP_URL}/projects"
        elif fault == "other-browser":
            # A link made from one browser's flow, opened in a browser with its own state.
            await login(harness, other, uid="owner", email="owner@example.com")
            await start(other, project["id"])
            browser = other
        elif fault == "no-code":
            del params["code"]
        elif fault == "cancelled":
            params = {"error": "access_denied", "state": state}
        elif fault == "bad-code":
            harness.google_drive.grant = None
        elif fault == "expired":
            async with harness.factory() as db:
                await db.execute(update(GoogleConnectionGrant).values(expires_at=datetime.now(UTC)))
                await db.commit()
        else:
            # The grant ran out and a later start cleared it; the cookie is still there.
            async with harness.factory() as db:
                await db.execute(delete(GoogleConnectionGrant))
                await db.commit()
            page = f"{APP_URL}/projects"
        before = [stored(item) for item in await grants(harness)]

        done = await browser.get(CALLBACK, params=params)
        assert refused(done, page, "GOOGLE_ACCESS_FAILED"), done.headers
        assert CODE not in done.text and CODE not in done.headers["location"]
        assert [stored(item) for item in await grants(harness)] == before
        assert all(item.secret_ciphertext is None for item in await grants(harness))
        # Google is asked only once the state proves this browser started a live flow.
        assert harness.google_drive.codes == ([CODE] if fault == "bad-code" else [])


def test_the_access_log_never_shows_the_code_of_either_callback(
    google_harness: Harness,
) -> None:
    def access_line(target: str, status: int) -> logging.LogRecord:
        return logging.LogRecord(
            "uvicorn.access",
            logging.INFO,
            __file__,
            0,
            '%s - "%s %s HTTP/%s" %d',
            ("127.0.0.1:5000", "GET", target, "1.1", status),
            None,
        )

    access = logging.getLogger("uvicorn.access")
    record = access_line(f"{CALLBACK}?code={CODE}&state=s", 302)
    slashed = access_line(f"{CALLBACK}/?code={CODE}", 307)
    sign_in = access_line(f"/api/v1/auth/google/callback?code={CODE}", 302)
    other = access_line("/api/v1/projects/p/connections?search=code", 200)
    for item in (record, slashed, sign_in, other):
        assert access.filter(item)
    assert record.getMessage() == f'127.0.0.1:5000 - "GET {CALLBACK} HTTP/1.1" 302'
    assert CODE not in slashed.getMessage() and CODE not in sign_in.getMessage()
    assert other.getMessage().endswith(
        '"GET /api/v1/projects/p/connections?search=code HTTP/1.1" 200'
    )
