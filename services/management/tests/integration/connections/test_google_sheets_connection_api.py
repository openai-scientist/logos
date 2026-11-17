from uuid import uuid4

import pytest

from management.connections.models import DataConnection
from tests.helpers.audit import audit_events
from tests.helpers.connections import (
    REFRESH_TOKEN,
    SPREADSHEET_ID,
    TITLE,
    connections,
    create_connection,
    create_sheets_connection,
    failure,
    google_account,
    google_grant,
    grant_ids,
    preview,
    reauthorize,
    stored_token,
    with_sheets,
)
from tests.helpers.harness import Harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.projects import PROJECTS, create_project

NEW_REFRESH_TOKEN = "second-refresh-token-never-shown-either"
TAB = {"type": "table", "schema": TITLE, "name": "Answers"}


@pytest.mark.asyncio
async def test_a_revoked_connection_is_reauthorized_by_the_same_google_account(
    google_harness: Harness,
) -> None:
    harness = google_harness
    async with harness.client() as client:
        # While the factory is still the fake one: a connection of another kind.
        session = await login(harness, client, uid="owner", email="owner@example.com")
        project = await create_project(client, session)
        database = await create_connection(client, session, project["id"])
        database_url = f"{PROJECTS}/{project['id']}/connections/{database.json()['data']['id']}"

        sheets = with_sheets(harness)
        account_id = await google_account(harness, client, session, project["id"])
        created = await create_sheets_connection(client, session, project["id"], account_id)
        assert created.status_code == 201, created.text
        url = f"{PROJECTS}/{project['id']}/connections/{created.json()['data']['id']}"
        headers = mutation_headers(session["csrf_token"])

        async def sheets_row() -> DataConnection:
            return next(row for row in await connections(harness) if row.kind == "google_sheets")

        # Google takes the access back: after 7 days in testing mode, or when the user does.
        harness.google_drive.revoked.add(REFRESH_TOKEN)
        tested = await client.post(f"{url}/test", headers=headers)
        assert tested.json()["data"]["last_error_code"] == "access_revoked"
        shown = await preview(client, session, url, TAB)
        assert failure(shown) == (422, "CONNECTION_FAILED", "access_revoked")
        assert "Reauthorize" in shown.json()["message"]

        # Another Google account, even one that can open the spreadsheet, is not accepted.
        sheets.spreadsheets[SPREADSHEET_ID].readers |= {"token-of-another-account"}
        other = await google_grant(
            harness,
            client,
            project["id"],
            refresh_token="token-of-another-account",
            subject="google-sub-2",
        )
        mismatch = await reauthorize(client, session, url, other)
        assert failure(mismatch) == (422, "GOOGLE_ACCOUNT_MISMATCH", None)
        assert stored_token(await sheets_row()) == REFRESH_TOKEN
        assert (await sheets_row()).last_error_code == "access_revoked"

        wrong_kind = await reauthorize(client, session, database_url, other)
        assert failure(wrong_kind) == (422, "CONNECTION_NOT_GOOGLE", None)
        unknown = await reauthorize(client, session, url, str(uuid4()))
        assert failure(unknown) == (422, "GOOGLE_GRANT_INVALID", None)

        # The right account, and a token that does not open the spreadsheet: nothing changes
        # and the grant can be tried again.
        fresh = await google_grant(harness, client, project["id"], refresh_token=NEW_REFRESH_TOKEN)
        closed = await reauthorize(client, session, url, fresh)
        assert failure(closed) == (422, "CONNECTION_FAILED", "permission_denied")
        assert stored_token(await sheets_row()) == REFRESH_TOKEN
        assert fresh in await grant_ids(harness)

        sheets.spreadsheets[SPREADSHEET_ID].readers |= {NEW_REFRESH_TOKEN}
        renewed = await reauthorize(client, session, url, fresh)
        assert renewed.status_code == 200, renewed.text
        assert renewed.json()["data"]["id"] == created.json()["data"]["id"]
        assert renewed.json()["data"]["last_error_code"] is None
        assert renewed.json()["data"]["config"] == created.json()["data"]["config"]
        assert stored_token(await sheets_row()) == NEW_REFRESH_TOKEN
        assert fresh not in await grant_ids(harness)
        for answer in (tested, shown, mismatch, closed, renewed):
            assert REFRESH_TOKEN not in answer.text and NEW_REFRESH_TOKEN not in answer.text

        spent = await reauthorize(client, session, url, fresh)
        assert failure(spent) == (422, "GOOGLE_GRANT_INVALID", None)
        shown = await preview(client, session, url, TAB)
        assert shown.status_code == 200, shown.text
        assert harness.google_drive.refreshed[-1] == NEW_REFRESH_TOKEN

    (event,) = await audit_events(harness, "connection.reauthorized")
    assert event.details == {"kind": "google_sheets", "spreadsheet_id": SPREADSHEET_ID}
