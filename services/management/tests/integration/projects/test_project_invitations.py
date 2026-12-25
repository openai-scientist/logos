from datetime import UTC, datetime, timedelta
from uuid import UUID

import pytest
from httpx import AsyncClient
from sqlalchemy import select, update

from management.audit.models import AuditEvent
from management.identity.bootstrap_admin import bootstrap_admin
from management.infra.email_templates import local_time
from management.projects.models import ProjectMembership
from tests.helpers.harness import Harness
from tests.helpers.identity import login, mutation_headers
from tests.helpers.notifications import kinds
from tests.helpers.projects import (
    INVITATIONS,
    MISSING,
    PROJECTS,
    accept_invitation,
    add_member,
    answer,
    code,
    create_project,
    invite_member,
)

USERS = "/api/v1/users"


async def expire(harness: Harness, membership_id: str) -> None:
    async with harness.factory() as db:
        await db.execute(
            update(ProjectMembership)
            .where(ProjectMembership.id == UUID(membership_id))
            .values(invite_expires_at=datetime.now(UTC) - timedelta(minutes=1))
        )
        await db.commit()


async def invitations(client: AsyncClient) -> list[dict]:
    response = await client.get(INVITATIONS)
    assert response.status_code == 200, response.text
    return response.json()["data"]


async def members(client: AsyncClient, project_id: str, **params: object) -> list[dict]:
    response = await client.get(f"{PROJECTS}/{project_id}/members", params=params)
    assert response.status_code == 200, response.text
    return response.json()["data"]


async def resend(client: AsyncClient, session: dict, project_id: str, membership_id: str):
    return await client.post(
        f"{PROJECTS}/{project_id}/members/{membership_id}/invite",
        headers=mutation_headers(session["csrf_token"]),
    )


async def raw_invite(client: AsyncClient, session: dict, project_id: str, email: str, role: str):
    return await client.post(
        f"{PROJECTS}/{project_id}/members",
        json={"email": email, "role": role},
        headers=mutation_headers(session["csrf_token"]),
    )


@pytest.mark.asyncio
async def test_an_invitation_gives_access_only_once_accepted(harness: Harness) -> None:
    async with harness.client() as manager_client, harness.client() as invitee_client:
        manager = await login(harness, manager_client, uid="manager", email="manager@example.com")
        invitee = await login(harness, invitee_client, uid="invitee", email="invitee@example.com")
        project = await create_project(manager_client, manager)
        project_url = f"{PROJECTS}/{project['id']}"

        invited = await invite_member(
            manager_client, manager, project["id"], "invitee@example.com", "researcher"
        )
        assert invited["status"] == "invited"
        assert invited["invite_email_sent"] is True
        assert invited["invite_expired"] is False
        lifetime = datetime.fromisoformat(invited["invite_expires_at"]) - datetime.fromisoformat(
            invited["invite_sent_at"]
        )
        # A project that never changed its access settings gives 7 days.
        assert lifetime == timedelta(days=7)
        (mail,) = harness.emails.sent
        assert mail["to"] == "invitee@example.com"
        assert mail["text"].startswith("Hello Invitee,\n")
        assert "Your role: Researcher\n" in mail["text"]
        # An email leaves the platform: it names neither the project nor the inviter (Q36).
        for leaked in ("Study A", "Manager"):
            assert leaked not in mail["subject"]
            assert leaked not in mail["text"]
            assert leaked not in mail["html"]
        expires = datetime.fromisoformat(invited["invite_expires_at"])
        assert f"Valid until: {local_time(expires)}, in 7 days\n" in mail["text"]
        # 09:00 UTC is 16:00 in Vietnam.
        assert local_time(datetime(2026, 10, 5, 9, 0, tzinfo=UTC)) == (
            "05 Oct 2026, 16:00 (Vietnam time, GMT+7)"
        )
        assert "1. Open the AI Research Platform and sign in.\n" in mail["text"]
        assert "2. Open your invitations and choose Accept or Decline.\n" in mail["text"]

        # Invited is not a member: the project does not exist for them yet.
        assert (await invitee_client.get(project_url)).status_code == 404
        assert (await invitee_client.get(f"{project_url}/members")).status_code == 404
        assert (await invitee_client.get(PROJECTS)).json()["data"] == []

        (mine,) = await invitations(invitee_client)
        assert mine["id"] == invited["id"]
        assert mine["project_id"] == project["id"]
        assert mine["project_name"] == "Study A"
        assert mine["role"] == "researcher"
        assert mine["invited_by_user_id"] == manager["user"]["id"]
        assert mine["invited_by_display_name"] == "Manager"
        assert mine["invite_expired"] is False
        assert await invitations(manager_client) == []

        # The manager sees who has not answered yet.
        listed = await members(manager_client, project["id"])
        assert {(item["email"], item["status"]) for item in listed} == {
            ("manager@example.com", "active"),
            ("invitee@example.com", "invited"),
        }
        pending = await members(manager_client, project["id"], status="invited")
        assert [item["email"] for item in pending] == ["invitee@example.com"]
        active = await members(manager_client, project["id"], status="active")
        assert [item["email"] for item in active] == ["manager@example.com"]

        accepted = await accept_invitation(invitee_client, invitee, invited["id"])
        assert accepted.status_code == 200, accepted.text
        assert accepted.json()["data"]["project_id"] == project["id"]
        assert (await invitee_client.get(project_url)).json()["data"]["my_role"] == "researcher"
        assert await invitations(invitee_client) == []
        joined = await members(invitee_client, project["id"], status="active")
        assert {item["email"] for item in joined} == {"manager@example.com", "invitee@example.com"}
        assert all(item["invite_expired"] is False for item in joined)

        # An answered invitation is gone.
        assert (await accept_invitation(invitee_client, invitee, invited["id"])).status_code == 404
        assert (await answer(invitee_client, invitee, invited["id"], "decline")).status_code == 404

    async with harness.factory() as db:
        actions = (
            await db.scalars(
                select(AuditEvent.action).where(AuditEvent.resource_id == invited["id"])
            )
        ).all()
    assert sorted(actions) == ["project.member_added", "project.member_invited"]


@pytest.mark.asyncio
async def test_who_can_be_invited_and_by_whom(harness: Harness) -> None:
    async with (
        harness.client() as manager_client,
        harness.client() as researcher_client,
        harness.client() as outsider_client,
        harness.client() as admin_client,
    ):
        manager = await login(harness, manager_client, uid="manager", email="manager@example.com")
        researcher = await login(
            harness, researcher_client, uid="researcher", email="researcher@example.com"
        )
        outsider = await login(
            harness, outsider_client, uid="outsider", email="outsider@example.com"
        )
        admin = await login(harness, admin_client, uid="pa", email="pa@example.com")
        await bootstrap_admin(
            "pa@example.com", settings=harness.settings, session_factory=harness.factory
        )
        project = await create_project(manager_client, manager)
        await add_member(
            manager_client, manager, project["id"], "researcher@example.com", "researcher"
        )
        harness.emails.sent.clear()

        member = await raw_invite(
            manager_client, manager, project["id"], "researcher@example.com", "researcher"
        )
        assert code(member) == (409, "MEMBERSHIP_EXISTS")

        # Members who do not manage the project, and people outside it, cannot invite.
        by_researcher = await raw_invite(
            researcher_client, researcher, project["id"], "outsider@example.com", "researcher"
        )
        assert by_researcher.status_code == 403
        by_outsider = await raw_invite(
            outsider_client, outsider, project["id"], "outsider@example.com", "researcher"
        )
        assert by_outsider.status_code == 404
        assert harness.emails.sent == []

        invited = await invite_member(
            manager_client, manager, project["id"], "outsider@example.com", "researcher"
        )
        twice = await raw_invite(
            manager_client, manager, project["id"], "outsider@example.com", "researcher"
        )
        assert code(twice) == (409, "MEMBERSHIP_EXISTS")
        assert len(harness.emails.sent) == 1

        # Someone else's invitation cannot be read or answered.
        assert await invitations(researcher_client) == []
        for action in ("accept", "decline"):
            stolen = await answer(researcher_client, researcher, invited["id"], action)
            assert stolen.status_code == 404
            assert (await answer(outsider_client, outsider, MISSING, action)).status_code == 404
        no_csrf = await outsider_client.post(f"{INVITATIONS}/{invited['id']}/accept")
        assert no_csrf.status_code == 403

        # A suspended account is not invited.
        suspended = await admin_client.patch(
            f"{USERS}/{outsider['user']['id']}/status",
            json={"status": "suspended"},
            headers=mutation_headers(admin["csrf_token"]),
        )
        assert suspended.status_code == 200, suspended.text
        again = await resend(manager_client, manager, project["id"], invited["id"])
        assert code(again) == (409, "USER_SUSPENDED")

        # An archived project takes no invitations.
        archived = await manager_client.post(
            f"{PROJECTS}/{project['id']}/archive", headers=mutation_headers(manager["csrf_token"])
        )
        assert archived.status_code == 200, archived.text
        late = await raw_invite(
            manager_client, manager, project["id"], "pa@example.com", "researcher"
        )
        assert code(late) == (409, "PROJECT_ARCHIVED")
        assert len(harness.emails.sent) == 1


@pytest.mark.asyncio
async def test_an_invitation_expires_and_only_then_can_be_sent_again(harness: Harness) -> None:
    async with (
        harness.client() as manager_client,
        harness.client() as invitee_client,
        harness.client() as researcher_client,
    ):
        manager = await login(harness, manager_client, uid="manager", email="manager@example.com")
        invitee = await login(harness, invitee_client, uid="invitee", email="invitee@example.com")
        researcher = await login(
            harness, researcher_client, uid="researcher", email="researcher@example.com"
        )
        project = await create_project(manager_client, manager)
        colleague = await add_member(
            manager_client, manager, project["id"], "researcher@example.com", "researcher"
        )
        invited = await invite_member(
            manager_client, manager, project["id"], "invitee@example.com", "researcher"
        )
        harness.emails.sent.clear()

        early = await resend(manager_client, manager, project["id"], invited["id"])
        assert code(early) == (409, "INVITE_STILL_VALID")
        denied = await resend(researcher_client, researcher, project["id"], invited["id"])
        assert denied.status_code == 403
        assert (await resend(manager_client, manager, project["id"], MISSING)).status_code == 404
        assert harness.emails.sent == []

        await expire(harness, invited["id"])
        (pending,) = await members(manager_client, project["id"], status="invited")
        assert pending["invite_expired"] is True
        (mine,) = await invitations(invitee_client)
        assert mine["invite_expired"] is True
        too_late = await accept_invitation(invitee_client, invitee, invited["id"])
        assert code(too_late) == (409, "INVITE_EXPIRED")
        assert (await invitee_client.get(f"{PROJECTS}/{project['id']}")).status_code == 404

        # Another manager sends it again and becomes the inviter who is told the answer.
        promoted = await manager_client.put(
            f"{PROJECTS}/{project['id']}/members/{colleague['id']}",
            json={"role": "project_manager"},
            headers=mutation_headers(manager["csrf_token"]),
        )
        assert promoted.status_code == 200, promoted.text
        harness.emails.accept = False
        unsent = await resend(researcher_client, researcher, project["id"], invited["id"])
        assert unsent.json()["data"]["invite_email_sent"] is False
        harness.emails.accept = True
        (mine,) = await invitations(invitee_client)
        assert mine["invited_by_display_name"] == "Researcher"
        assert mine["invite_expired"] is False
        await expire(harness, invited["id"])

        sent_again = await resend(manager_client, manager, project["id"], invited["id"])
        assert sent_again.status_code == 200, sent_again.text
        renewed = sent_again.json()["data"]
        assert renewed["id"] == invited["id"]
        assert renewed["status"] == "invited"
        assert renewed["invite_expired"] is False
        assert renewed["invite_email_sent"] is True
        assert renewed["invite_expires_at"] > invited["invite_expires_at"]
        assert [mail["to"] for mail in harness.emails.sent] == ["invitee@example.com"]
        # One notice, not one per sending.
        assert await kinds(invitee_client) == ["project_invited"]
        # A new day starts, so it cannot be sent once more straight away.
        early = await resend(manager_client, manager, project["id"], invited["id"])
        assert code(early) == (409, "INVITE_STILL_VALID")

        accepted = await accept_invitation(invitee_client, invitee, invited["id"])
        assert accepted.status_code == 200, accepted.text
        joined = await resend(manager_client, manager, project["id"], invited["id"])
        assert code(joined) == (409, "INVITE_NOT_PENDING")
        assert len(harness.emails.sent) == 1


async def test_an_invitation_from_someone_who_lost_the_right_to_invite_is_void(
    harness: Harness,
) -> None:
    async with (
        harness.client() as pm,
        harness.client() as researcher,
        harness.client() as guest,
    ):
        manager = await login(harness, pm, uid="pm", email="pm@example.com")
        res = await login(harness, researcher, uid="res", email="res@example.com")
        invited = await login(harness, guest, uid="guest", email="guest@example.com")
        project = await create_project(pm, manager)
        settings = f"{PROJECTS}/{project['id']}/settings/access"
        opened = await pm.patch(
            settings,
            json={"version": 0, "values": {"inviters": "researchers"}},
            headers=mutation_headers(manager["csrf_token"]),
        )
        assert opened.status_code == 200, opened.text
        await add_member(pm, manager, project["id"], "res@example.com", "researcher")
        invitation = await invite_member(
            researcher, res, project["id"], "guest@example.com", "researcher"
        )
        closed = await pm.patch(
            settings,
            json={"version": 1, "values": {"inviters": "managers"}},
            headers=mutation_headers(manager["csrf_token"]),
        )
        assert closed.status_code == 200, closed.text

        refused = await accept_invitation(guest, invited, invitation["id"])
        assert code(refused) == (409, "INVALID_STATE")
        assert refused.json()["error"]["reason"] == "INVITER_NOT_AUTHORISED"
        assert code(await guest.get(f"{PROJECTS}/{project['id']}")) == (404, "NOT_FOUND")
    async with harness.factory() as db:
        row = await db.get(ProjectMembership, UUID(invitation["id"]))
        assert row.status == "revoked"


async def as_reviewer(harness: Harness, membership_id: str) -> None:
    """A Reviewer invitation can no longer be made; this is one stored before the role retired."""
    async with harness.factory() as db:
        await db.execute(
            update(ProjectMembership)
            .where(ProjectMembership.id == UUID(membership_id))
            .values(role_code="reviewer")
        )
        await db.commit()


@pytest.mark.asyncio
@pytest.mark.parametrize("expired", [False, True])
async def test_an_old_reviewer_invitation_cannot_be_accepted(
    harness: Harness, expired: bool
) -> None:
    async with harness.client() as pm, harness.client() as guest:
        manager = await login(harness, pm, uid="pm", email="pm@example.com")
        invited = await login(harness, guest, uid="guest", email="guest@example.com")
        project = await create_project(pm, manager)
        invitation = await invite_member(
            pm, manager, project["id"], "guest@example.com", "researcher"
        )
        await as_reviewer(harness, invitation["id"])
        if expired:
            await expire(harness, invitation["id"])
            again = await resend(pm, manager, project["id"], invitation["id"])
            assert code(again) == (409, "INVALID_STATE")
            assert again.json()["error"]["reason"] == "M02.ROLE_RETIRED"

        refused = await accept_invitation(guest, invited, invitation["id"])
        assert code(refused) == (409, "INVALID_STATE")
        assert refused.json()["error"]["reason"] == "M02.ROLE_RETIRED"
        assert "Project Manager" in refused.json()["message"]
        assert code(await guest.get(f"{PROJECTS}/{project['id']}")) == (404, "NOT_FOUND")
        assert await invitations(guest) == []
    async with harness.factory() as db:
        row = await db.get(ProjectMembership, UUID(invitation["id"]))
        assert row.status == "revoked"
        audit = await db.scalar(
            select(AuditEvent).where(AuditEvent.action == "project.invite_voided")
        )
        assert audit.details["reason"] == "role_retired"


@pytest.mark.asyncio
async def test_an_old_reviewer_invitation_can_still_be_declined(harness: Harness) -> None:
    async with harness.client() as pm, harness.client() as guest:
        manager = await login(harness, pm, uid="pm", email="pm@example.com")
        invited = await login(harness, guest, uid="guest", email="guest@example.com")
        project = await create_project(pm, manager)
        invitation = await invite_member(
            pm, manager, project["id"], "guest@example.com", "researcher"
        )
        await as_reviewer(harness, invitation["id"])

        declined = await answer(guest, invited, invitation["id"], "decline")
        assert declined.status_code == 200, declined.text


@pytest.mark.asyncio
async def test_someone_without_an_account_is_invited_and_joins(harness: Harness) -> None:
    async with harness.client() as manager_client, harness.client() as new_client:
        manager = await login(harness, manager_client, uid="manager", email="manager@example.com")
        project = await create_project(manager_client, manager)
        harness.emails.sent.clear()

        invited = await invite_member(
            manager_client, manager, project["id"], "new.person@example.com", "researcher"
        )
        assert (invited["status"], invited["invite_email_sent"]) == ("invited", True)
        (mail,) = harness.emails.sent
        assert mail["to"] == "new.person@example.com"
        assert "sign in with this email address" in mail["text"]
        assert "6-digit code" in mail["text"]
        assert "Study A" not in mail["text"]
        again = await raw_invite(
            manager_client, manager, project["id"], "new.person@example.com", "researcher"
        )
        assert code(again) == (409, "MEMBERSHIP_EXISTS")

        # The account is theirs once they sign in, with the invitation waiting in it.
        person = await login(harness, new_client, uid="new", email="new.person@example.com")
        (mine,) = await invitations(new_client)
        assert mine["id"] == invited["id"]
        accepted = await accept_invitation(new_client, person, invited["id"])
        assert accepted.status_code == 200, accepted.text

    async with harness.factory() as db:
        opened = (
            await db.scalars(
                select(AuditEvent).where(AuditEvent.action == "user.created_by_invite")
            )
        ).all()
    assert [str(event.actor_user_id) for event in opened] == [manager["user"]["id"]]


@pytest.mark.asyncio
async def test_new_accounts_by_invitation_have_limits(harness: Harness, monkeypatch) -> None:
    from management.projects import service

    async with harness.client() as client:
        manager = await login(harness, client, uid="manager", email="manager@example.com")
        project = await create_project(client, manager)
        monkeypatch.setattr(service, "NEW_ACCOUNTS_PER_DAY", 1)
        await invite_member(client, manager, project["id"], "one@example.com", "researcher")
        over = await raw_invite(client, manager, project["id"], "two@example.com", "researcher")
        assert code(over) == (429, "INVITE_LIMIT_REACHED")

        async def closed(db, email):
            return False

        monkeypatch.setattr(service, "may_sign_up", closed)
        refused = await raw_invite(client, manager, project["id"], "two@example.com", "researcher")
        assert code(refused) == (403, "INVITE_SIGN_UP_NOT_ALLOWED")


@pytest.mark.asyncio
async def test_a_researcher_asks_the_managers_for_more_tokens(harness: Harness) -> None:
    async with harness.client() as manager_client, harness.client() as researcher_client:
        manager = await login(harness, manager_client, uid="manager", email="manager@example.com")
        researcher = await login(
            harness, researcher_client, uid="researcher", email="researcher@example.com"
        )
        project = await create_project(manager_client, manager)
        await add_member(
            manager_client, manager, project["id"], "researcher@example.com", "researcher"
        )
        url = f"{PROJECTS}/{project['id']}/spending/requests"
        body = {"message": "  Two more designs to run. "}
        asked = await researcher_client.post(
            url, json=body, headers=mutation_headers(researcher["csrf_token"])
        )
        assert asked.status_code == 201, asked.text
        again = await researcher_client.post(
            url, json=body, headers=mutation_headers(researcher["csrf_token"])
        )
        assert code(again) == (429, "ALREADY_ASKED")
        own = await manager_client.post(
            url, json={}, headers=mutation_headers(manager["csrf_token"])
        )
        assert code(own) == (409, "CAN_CHANGE_LIMIT")

        notices = (await manager_client.get("/api/v1/notifications")).json()["data"]
        (notice,) = [n for n in notices if n["kind"] == "tokens_requested"]
        assert notice["note"] == "Two more designs to run."
        assert notice["actor_user_id"] == researcher["user"]["id"]
        assert "tokens_requested" not in await kinds(researcher_client)
