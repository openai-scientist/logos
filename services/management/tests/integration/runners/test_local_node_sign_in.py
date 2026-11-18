"""Local Node sign-in: PKCE through the browser, a trusted device, project connections that a
Project Manager approves, rotating refresh tokens and device revocation."""

import base64
import hashlib
import secrets
from uuid import uuid4

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from httpx import AsyncClient

from tests.helpers.harness import Harness
from tests.helpers.identity import ORIGIN, login, mutation_headers, upload
from tests.helpers.projects import PROJECTS, add_member, create_project
from tests.helpers.runners import CLAIM, DATASETS, bearer, registration

NODE_AUTH = "/api/v1/node-auth"
DEVICES = "/api/v1/users/me/node-devices"
REDIRECT = "http://127.0.0.1:53682/callback"


@pytest.mark.asyncio
async def test_device_capabilities_are_saved_for_every_connected_runner(harness: Harness) -> None:
    async with harness.client() as client:
        session = await login(harness, client, uid="owner", email="owner@example.com")
        projects = [await create_project(client, session, name=f"Study {i}") for i in range(2)]
        tokens = await sign_in(client, session, str(uuid4()), Ed25519PrivateKey.generate())
        headers = bearer(tokens["access_token"])
        for project in projects:
            connected = await client.post(
                f"{NODE_AUTH}/projects/{project['id']}/connection", headers=headers
            )
            assert connected.status_code == 200, connected.text
        manifest = {
            "contract_version": "1",
            "node_version": "0.1.0",
            "families": [],
            "floors": {"min_cell": 5, "k_min": 5},
            "isolation": "none",
            "runtime_pin_sha256": None,
        }
        response = await client.put(
            "/api/v1/internal/runner/capabilities", headers=headers, json=manifest
        )
        assert response.status_code == 204, response.text
        for project in projects:
            runners = (await client.get(f"{PROJECTS}/{project['id']}/runners")).json()["data"]
            assert len(runners) == 1
            assert runners[0]["capabilities"] == manifest


@pytest.mark.asyncio
async def test_pairing_code_routes_are_removed(harness: Harness) -> None:
    async with harness.client() as client:
        session = await login(harness, client, uid="owner", email="owner@example.com")
        project = await create_project(client, session)
        headers = mutation_headers(session["csrf_token"])

        exchange = await client.post("/api/v1/runner-pairings/exchange", json={})
        create_code = await client.post(
            f"{PROJECTS}/{project['id']}/runners/pairing-codes",
            json={"name": "Lab workstation"},
            headers=headers,
        )

        assert exchange.status_code in {404, 405}
        assert create_code.status_code in {404, 405}


def pkce() -> tuple[str, str]:
    verifier = secrets.token_urlsafe(48)
    challenge = (
        base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
    )
    return verifier, challenge


def device(node_id: str, key: Ed25519PrivateKey) -> dict:
    return {
        "node_id": node_id,
        "public_key": key.public_key().public_bytes_raw().hex(),
        "name": "ignored, the approved name wins",
        "node_version": "local-node/0.1.0",
        "ledger_head": {"sequence": 0, "entry_hash": "genesis"},
    }


async def approve_sign_in(client: AsyncClient, session: dict, challenge: str, **more) -> dict:
    body = {
        "client_id": "logos-local-node",
        "redirect_uri": REDIRECT,
        "code_challenge": challenge,
        "code_challenge_method": "S256",
        "state": "state-" + "x" * 20,
        "device_name": "Lab workstation",
    } | more
    return await client.post(
        f"{NODE_AUTH}/authorize", json=body, headers=mutation_headers(session["csrf_token"])
    )


async def sign_in(client: AsyncClient, session: dict, node_id: str, key) -> dict:
    verifier, challenge = pkce()
    approved = await approve_sign_in(client, session, challenge)
    assert approved.status_code == 200, approved.text
    redirect = approved.json()["data"]["redirect_to"]
    assert redirect.startswith(REDIRECT + "?code=") and "state=state-" in redirect
    code = redirect.split("code=")[1].split("&")[0]
    async with AsyncClient(transport=client._transport, base_url=ORIGIN) as node:
        exchanged = await node.post(
            f"{NODE_AUTH}/token",
            json={
                "grant_type": "authorization_code",
                "code": code,
                "code_verifier": verifier,
                "redirect_uri": REDIRECT,
                "device": device(node_id, key),
            },
        )
    assert exchanged.status_code == 200, exchanged.text
    return exchanged.json()["data"]


@pytest.mark.asyncio
async def test_sign_in_needs_loopback_pkce_and_a_one_time_code(harness: Harness) -> None:
    async with harness.client() as client:
        session = await login(harness, client, uid="res", email="res@example.com")
        verifier, challenge = pkce()
        for bad in (
            {"redirect_uri": "http://evil.example/callback"},
            {"redirect_uri": "http://localhost:53682/callback"},
            {"code_challenge_method": "plain"},
            {"state": "short"},
            {"client_id": "other"},
        ):
            refused = await approve_sign_in(client, session, challenge, **bad)
            assert refused.status_code == 400, bad
        # The browser side needs the user's session.
        async with AsyncClient(transport=client._transport, base_url=ORIGIN) as anonymous:
            assert (
                await approve_sign_in(anonymous, {"csrf_token": ""}, challenge)
            ).status_code in (
                401,
                403,
            )
        approved = await approve_sign_in(client, session, challenge)
        code = approved.json()["data"]["redirect_to"].split("code=")[1].split("&")[0]
        token = {
            "grant_type": "authorization_code",
            "code": code,
            "code_verifier": secrets.token_urlsafe(48),  # not the one behind the challenge
            "redirect_uri": REDIRECT,
            "device": device(str(uuid4()), Ed25519PrivateKey.generate()),
        }
        wrong = await client.post(f"{NODE_AUTH}/token", json=token)
        assert wrong.status_code == 400 and wrong.json()["error"]["code"] == "INVALID_GRANT"
        # A failed attempt spends the code.
        again = await client.post(f"{NODE_AUTH}/token", json=token | {"code_verifier": verifier})
        assert again.status_code == 400

        config = await client.get(f"{NODE_AUTH}/config")
        assert config.json()["data"]["authorize_url"].endswith("/devices/authorize")


@pytest.mark.asyncio
async def test_a_researchers_device_connects_after_approval_and_can_be_revoked(
    harness: Harness,
) -> None:
    harness.app.state.settings.job_long_poll_seconds = 0
    async with harness.client() as pm, harness.client() as researcher:
        manager = await login(harness, pm, uid="pm", email="pm@example.com")
        res = await login(harness, researcher, uid="res", email="res@example.com")
        project = await create_project(pm, manager)
        await add_member(pm, manager, project["id"], "res@example.com", "researcher")

        node_id, key = str(uuid4()), Ed25519PrivateKey.generate()
        tokens = await sign_in(researcher, res, node_id, key)
        access = tokens["access_token"]
        assert tokens["user"]["email"] == "res@example.com"

        # Signed in: the account is known, no project is reachable yet.
        me = (await researcher.get(f"{NODE_AUTH}/me", headers=bearer(access))).json()["data"]
        assert me["device"]["name"] == "Lab workstation"
        listed = {p["id"]: p for p in me["projects"]}
        assert listed[project["id"]]["connection"] is None
        assert (await researcher.post(CLAIM, headers=bearer(access))).status_code == 204
        refused = await researcher.post(
            DATASETS, json=registration(project_id=project["id"]), headers=bearer(access)
        )
        assert refused.status_code == 403 and refused.json()["code"] == "PROJECT_NOT_CONNECTED"

        # A Researcher's connection waits for the Project Manager.
        connected = await researcher.post(
            f"{NODE_AUTH}/projects/{project['id']}/connection", headers=bearer(access)
        )
        connection = {p["id"]: p for p in connected.json()["data"]["projects"]}[project["id"]][
            "connection"
        ]
        assert connection["approval"] == "pending"
        refused = await researcher.post(
            DATASETS, json=registration(project_id=project["id"]), headers=bearer(access)
        )
        assert refused.status_code == 403

        runners = (await pm.get(f"{PROJECTS}/{project['id']}/runners")).json()["data"]
        assert runners[0]["connection"] == "signed_in" and runners[0]["approval"] == "pending"
        assert runners[0]["owner_email"] == "res@example.com"
        denied = await researcher.post(
            f"{PROJECTS}/{project['id']}/runners/{connection['runner_id']}/approve",
            headers=mutation_headers(res["csrf_token"]),
        )
        assert denied.status_code == 403
        approved = await pm.post(
            f"{PROJECTS}/{project['id']}/runners/{connection['runner_id']}/approve",
            headers=mutation_headers(manager["csrf_token"]),
        )
        assert approved.status_code == 200, approved.text

        registered = await researcher.post(
            DATASETS, json=registration(project_id=project["id"]), headers=bearer(access)
        )
        assert registered.status_code == 201, registered.text
        head = await researcher.get("/api/v1/internal/runner/releases/head", headers=bearer(access))
        assert head.json() == {"sequence": 0, "entry_hash": "genesis"}

        # Refresh tokens rotate; using an old one again ends the whole family.
        rotated = await researcher.post(
            f"{NODE_AUTH}/token",
            json={"grant_type": "refresh_token", "refresh_token": tokens["refresh_token"]},
        )
        assert rotated.status_code == 200
        new = rotated.json()["data"]
        old = await researcher.get(f"{NODE_AUTH}/me", headers=bearer(access))
        assert old.status_code == 401
        reused = await researcher.post(
            f"{NODE_AUTH}/token",
            json={"grant_type": "refresh_token", "refresh_token": tokens["refresh_token"]},
        )
        assert reused.status_code == 400
        gone = await researcher.get(f"{NODE_AUTH}/me", headers=bearer(new["access_token"]))
        assert gone.status_code == 401

        # Signing in again on the same node keeps the device and its approved connection.
        again = await sign_in(researcher, res, node_id, key)
        assert again["device_id"] == tokens["device_id"]
        me = (await researcher.get(f"{NODE_AUTH}/me", headers=bearer(again["access_token"]))).json()
        assert {p["id"]: p for p in me["data"]["projects"]}[project["id"]]["connection"][
            "approval"
        ] == "approved"

        # Removing the device from the account ends tokens and connections.
        listed = (await researcher.get(DEVICES)).json()["data"]
        assert listed[0]["projects"] == [project["id"]]
        removed = await researcher.delete(
            f"{DEVICES}/{tokens['device_id']}", headers=mutation_headers(res["csrf_token"])
        )
        assert removed.status_code == 204
        after = await researcher.get(f"{NODE_AUTH}/me", headers=bearer(again["access_token"]))
        assert after.status_code == 401 and after.json()["error"]["code"] == "DEVICE_REVOKED"
        runners = (await pm.get(f"{PROJECTS}/{project['id']}/runners")).json()["data"]
        assert runners[0]["revoked"] is True


@pytest.mark.asyncio
async def test_a_project_managers_device_is_approved_at_once_and_reviewers_cannot_connect(
    harness: Harness,
) -> None:
    async with harness.client() as pm, harness.client() as reviewer:
        manager = await login(harness, pm, uid="pm", email="pm@example.com")
        rev = await login(harness, reviewer, uid="rev", email="rev@example.com")
        project = await create_project(pm, manager)
        await add_member(pm, manager, project["id"], "rev@example.com", "reviewer")

        mine = await sign_in(pm, manager, str(uuid4()), Ed25519PrivateKey.generate())
        connected = await pm.post(
            f"{NODE_AUTH}/projects/{project['id']}/connection", headers=bearer(mine["access_token"])
        )
        assert {p["id"]: p for p in connected.json()["data"]["projects"]}[project["id"]][
            "connection"
        ]["approval"] == "approved"

        theirs = await sign_in(reviewer, rev, str(uuid4()), Ed25519PrivateKey.generate())
        me = (await reviewer.get(f"{NODE_AUTH}/me", headers=bearer(theirs["access_token"]))).json()
        assert me["data"]["projects"] == []  # reviewers have no project to connect
        refused = await reviewer.post(
            f"{NODE_AUTH}/projects/{project['id']}/connection",
            headers=bearer(theirs["access_token"]),
        )
        assert refused.status_code == 403

        disconnected = await pm.delete(
            f"{NODE_AUTH}/projects/{project['id']}/connection",
            headers=bearer(mine["access_token"]),
        )
        assert {p["id"]: p for p in disconnected.json()["data"]["projects"]}[project["id"]][
            "connection"
        ] is None


@pytest.mark.asyncio
async def test_the_node_gets_its_users_picture_and_only_that(harness: Harness) -> None:
    png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
    async with harness.client() as client:
        session = await login(harness, client, uid="owner", email="owner@example.com")
        tokens = await sign_in(client, session, str(uuid4()), Ed25519PrivateKey.generate())
        headers = bearer(tokens["access_token"])
        route = f"{NODE_AUTH}/account/avatar"
        assert tokens["user"]["avatar_url"] is None
        assert (await client.get(route, headers=headers)).status_code == 404
        assert (await client.get(route)).status_code == 401

        uploaded = await upload(client, session, png)
        assert uploaded.status_code == 200, uploaded.text
        account = (await client.get(f"{NODE_AUTH}/me", headers=headers)).json()["data"]["user"]
        assert account["avatar_url"].startswith(f"{route}?v=")
        served = await client.get(account["avatar_url"], headers=headers)
        assert served.status_code == 200
        assert served.content == png
        assert served.headers["content-type"] == "image/png"

        rotated = await client.post(
            f"{NODE_AUTH}/token",
            json={"grant_type": "refresh_token", "refresh_token": tokens["refresh_token"]},
        )
        assert rotated.json()["data"]["user"]["avatar_url"] == account["avatar_url"]

        removed = await client.delete(
            f"{DEVICES}/{tokens['device_id']}", headers=mutation_headers(session["csrf_token"])
        )
        assert removed.status_code == 204
        after = await client.get(route, headers=bearer(rotated.json()["data"]["access_token"]))
        assert after.status_code == 401
