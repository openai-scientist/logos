"""A project's studies: what gives them, what takes one, and a payment SePay reports."""

import hashlib
import hmac
import json
import time
from datetime import UTC, datetime, timedelta
from uuid import UUID

import httpx
import pytest_asyncio
from sqlalchemy import select

from management.billing.models import CreditGrant, PaymentAccount, PaymentOrder, PaymentTransaction
from management.billing.settings import BillingSettings
from management.billing.wallet import after_months, remind_of_ending
from management.core.errors import APIError
from management.identity.models import UserPlatformRole
from management.workspace import runs
from management.workspace.models import Workspace
from management.workspace.record import study_writes
from tests.helpers.harness import Harness
from tests.helpers.projects import PROJECTS, code, create_project
from tests.integration.workspace.helpers import study, workspace

SECRET = "sepay-secret-for-tests"
ACCOUNT = "0000000002"
WEBHOOK = "/api/v1/billing/sepay/webhook"


@pytest_asyncio.fixture
async def sepay(harness: Harness) -> Harness:
    async with harness.factory() as db:
        sealed = harness.app.state.secret_box.seal({"secret": SECRET})
        db.add(PaymentAccount(enabled=True, bank="MBBank", number=ACCOUNT, secret_encrypted=sealed))
        await db.commit()
    return harness


async def become_admin(harness: Harness, s) -> None:
    async with harness.factory() as db:
        db.add(UserPlatformRole(user_id=UUID(s.session["user"]["id"]), role_code="platform_admin"))
        await db.commit()


async def billing_of(client, project_id: str) -> dict:
    response = await client.get(f"{PROJECTS}/{project_id}/billing")
    assert response.status_code == 200, response.text
    return response.json()["data"]


async def start(client, s, ws: dict):
    return await client.post(
        f"{s.base}/{ws['id']}/runs", json={"title": "A study"}, headers=s.headers
    )


async def open_data(harness, ws: dict) -> str:
    """A data Run opened below the API, which asks for a dataset first; the refusal's code if any"""
    try:
        async with study_writes(harness.app.state, UUID(ws["id"])) as db:
            row = await db.get(Workspace, UUID(ws["id"]))
            await runs.start_run(db, harness.app.state, row, actor_user_id=None, title="Data")
    except APIError as refused:
        return refused.code
    return "opened"


async def end(harness, ws: dict, run_id: str, status: str) -> None:
    async with study_writes(harness.app.state, UUID(ws["id"])) as db:
        row = await db.get(Workspace, UUID(ws["id"]))
        await runs.finish_run(
            harness.app.state, db, row, run_id, status=status, reason="r", actor_user_id=None
        )


async def order(client, s, product: str) -> dict:
    response = await client.post(
        f"{PROJECTS}/{s.project['id']}/billing/orders",
        json={"product": product},
        headers=s.headers,
    )
    assert response.status_code == 201, response.text
    return response.json()["data"]


async def report(client, *, secret=SECRET, age=0, **fields):
    body = {
        "id": 1, "gateway": "MBBank", "accountNumber": ACCOUNT, "subAccount": None, "code": None,
        "content": "", "transferType": "in", "transferAmount": 0, "referenceCode": "FT1", **fields,
    }  # fmt: skip
    raw, at = json.dumps(body).encode(), str(int(time.time()) - age)
    signed = hmac.new(secret.encode(), at.encode() + b"." + raw, hashlib.sha256).hexdigest()
    return await client.post(
        WEBHOOK,
        content=raw,
        headers={
            "content-type": "application/json",
            "x-sepay-timestamp": at,
            "x-sepay-signature": f"sha256={signed}",
        },
    )


def test_a_larger_plan_makes_a_study_cheaper():
    billing = BillingSettings()
    offers = {p: billing.offer(p) for p in ("plus", "pro", "topup")}
    assert offers == {
        "plus": (3, 550_000),
        "pro": (7, 1_250_000),
        "topup": (1, 200_000),
    }
    each = {p: vnd / n for p, (n, vnd) in offers.items()}
    assert each["pro"] < each["plus"] < each["topup"]


async def test_only_the_first_project_of_a_person_is_given_a_study(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        second = await create_project(client, s.session, name="Study B")
        first = await billing_of(client, s.project["id"])
        assert (first["plan"], first["credits_left"]) == ("free", 1)
        assert (await billing_of(client, second["id"]))["credits_left"] == 0


async def test_a_study_takes_one_credit_and_the_rest_of_it_none(harness: Harness):
    await harness.set_platform(billing={"enabled": True})
    async with harness.client() as client:
        s = await study(harness, client)
        data = await workspace(client, s, kind="data")
        question = await workspace(client, s, kind="question", name="Q")
        design = await workspace(client, s, kind="design", name="D")
        left = lambda: billing_of(client, s.project["id"])  # noqa: E731

        assert await open_data(harness, data) == "opened"
        assert (await left())["credits_left"] == 1
        made = await start(client, s, question)
        assert made.status_code == 201, made.text
        assert (await left())["credits_left"] == 0

        # another question beside it is another study, and nothing of it is kept
        assert code(await start(client, s, question)) == (409, "PROJECT_CREDITS_SPENT")
        listed = (await client.get(f"{s.base}/{question['id']}/runs")).json()["data"]
        assert len(listed) == 1

        # one that gave no question leaves its credit to the next
        await end(harness, question, made.json()["data"]["id"], "failed")
        again = await start(client, s, question)
        assert again.status_code == 201, again.text
        assert code(await start(client, s, question)) == (409, "PROJECT_CREDITS_SPENT")
        await end(harness, question, again.json()["data"]["id"], "stopped")
        last = await start(client, s, question)
        assert last.status_code == 201, last.text
        await end(harness, question, last.json()["data"]["id"], "completed")
        assert code(await start(client, s, question)) == (409, "PROJECT_CREDITS_SPENT")

        # what is under way goes on, its data too; new data waits for a credit
        assert (await start(client, s, design)).status_code == 201
        assert await open_data(harness, data) == "opened"
        other = await workspace(client, s, kind="data", name="Data B")
        assert await open_data(harness, other) == "PROJECT_CREDITS_SPENT"


async def test_credits_stop_nothing_while_billing_is_off(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        question = await workspace(client, s, kind="question")
        for _ in range(3):
            assert (await start(client, s, question)).status_code == 201
        assert (await billing_of(client, s.project["id"]))["credits_left"] == 1


async def test_a_signed_transfer_gives_the_plan_once(sepay: Harness):
    async with sepay.client() as client:
        s = await study(sepay, client)
        plus = await order(client, s, "plus")
        assert (await order(client, s, "plus"))["id"] == plus["id"]
        assert str(plus["vnd"]) in plus["qr_url"] and plus["code"] in plus["qr_url"]
        paid = {"content": f"MBVCB {plus['code']} chuyen tien", "transferAmount": plus["vnd"]}

        assert (await report(client, **paid, secret="other")).status_code == 401
        assert (await report(client, **paid, age=600)).status_code == 401
        assert (await report(client, **paid, accountNumber="999")).status_code == 200
        assert (await report(client, **paid, transferType="out")).status_code == 200
        short = {**paid, "transferAmount": plus["vnd"] - 1}
        assert (await report(client, **short, id=2)).status_code == 200
        assert (await billing_of(client, s.project["id"]))["credits_left"] == 1

        for transfer in (3, 3, 4):  # reported twice, then paid twice
            response = await report(client, **paid, id=transfer)
            assert response.status_code == 200 and response.json()["success"] is True
        now = await billing_of(client, s.project["id"])
        assert (now["plan"], now["credits_left"]) == ("plus", 4)
        # the plan's credits end, so they are spent first
        assert [g["kind"] for g in now["grants"]] == ["plus", "free"]
        read = await client.get(f"{PROJECTS}/{s.project['id']}/billing/orders/{plus['id']}")
        assert read.json()["data"]["status"] == "paid"
        async with sepay.factory() as db:
            kept = await db.scalars(select(PaymentTransaction).order_by(PaymentTransaction.id))
            assert [(t.id, t.outcome) for t in kept] == [
                (2, "wrong_amount"), (3, "credited"), (4, "paid_before"),
            ]  # fmt: skip


async def test_plans_add_up_in_one_period_that_never_gets_shorter(sepay: Harness):
    async with sepay.client() as client:
        s = await study(sepay, client)
        transfers = iter(range(1, 10))

        async def buy(product: str) -> tuple[str, int, datetime]:
            bought = await order(client, s, product)
            paid = {"code": bought["code"], "transferAmount": bought["vnd"]}
            assert (await report(client, **paid, id=next(transfers))).status_code == 200
            now = await billing_of(client, s.project["id"])
            ends = {g["expires_at"] for g in now["grants"] if g["kind"] in ("plus", "pro")}
            assert ends == {now["plan_ends_at"]}  # what was left before lasts as long
            return now["plan"], now["credits_left"], datetime.fromisoformat(now["plan_ends_at"])

        async def spend(kind: str) -> None:
            async with sepay.factory() as db:
                for grant in await db.scalars(select(CreditGrant).where(CreditGrant.kind == kind)):
                    grant.used = grant.amount
                await db.commit()

        plan, left, first = await buy("plus")
        assert (plan, left) == ("plus", 4)
        # a larger plan starts at once, with a month from today
        plan, left, upgraded = await buy("pro")
        assert (plan, left) == ("pro", 11)
        assert first <= upgraded < first + timedelta(days=1)
        # the same plan again is a month more
        plan, left, longer = await buy("pro")
        assert (plan, left, longer) == ("pro", 18, after_months(upgraded, 1))
        # a smaller plan adds its studies and takes nothing away
        assert await buy("plus") == ("pro", 21, longer)
        assert (await buy("topup"))[1:] == (22, longer)

        await spend("pro")
        assert (await billing_of(client, s.project["id"]))["plan"] == "plus"
        await spend("plus")
        now = await billing_of(client, s.project["id"])
        assert (now["plan"], now["credits_left"]) == ("pro", 2)


async def test_only_an_admin_gives_credits_by_hand(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        url = f"/api/v1/admin/billing/projects/{s.project['id']}/grants"
        body = {"product": "pro", "reason": "Pilot"}
        assert (await client.post(url, json=body, headers=s.headers)).status_code == 403
        await become_admin(harness, s)
        made = await client.post(url, json=body, headers=s.headers)
        assert made.status_code == 201, made.text
        assert (made.json()["data"]["plan"], made.json()["data"]["credits_left"]) == ("pro", 8)


async def test_an_order_needs_payment_to_be_set_up(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        url = f"{PROJECTS}/{s.project['id']}/billing/orders"
        response = await client.post(url, json={"product": "pro"}, headers=s.headers)
        assert code(response) == (503, "PAYMENT_OFF")
        assert (await report(client)).status_code == 503


async def test_an_admin_sets_where_money_goes_and_the_secret_is_never_shown(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        url = "/api/v1/admin/billing/payment-account"
        body = {"enabled": True, "bank": "MBBank", "account_number": ACCOUNT,
                "account_name": "NGUYEN VAN A"}  # fmt: skip
        assert (await client.put(url, json=body, headers=s.headers)).status_code == 403
        assert (await client.get(url)).status_code == 403
        await become_admin(harness, s)

        assert code(await client.put(url, json=body, headers=s.headers)) == (422, "SECRET_REQUIRED")
        assert (await client.get(url)).json()["data"]["bank"] is None  # nothing was kept

        saved = await client.put(url, json={**body, "webhook_secret": SECRET}, headers=s.headers)
        assert saved.status_code == 200, saved.text
        # changing the account keeps the secret
        changed = {**body, "account_number": "0000000009"}
        again = await client.put(url, json=changed, headers=s.headers)
        read = await client.get(url)
        assert read.json()["data"] == again.json()["data"]
        assert read.json()["data"]["secret_saved"] is True
        assert SECRET not in saved.text + again.text + read.text
        async with harness.factory() as db:
            assert SECRET not in (await db.get(PaymentAccount, 1)).secret_encrypted

        bought = await order(client, s, "plus")
        assert "0000000009" in bought["qr_url"]
        # off: nothing new is sold, and what was ordered before still counts
        off = await client.put(url, json={**changed, "enabled": False}, headers=s.headers)
        assert off.status_code == 200
        orders = f"{PROJECTS}/{s.project['id']}/billing/orders"
        refused = await client.post(orders, json={"product": "pro"}, headers=s.headers)
        assert code(refused) == (503, "PAYMENT_OFF")
        paid = {"code": bought["code"], "transferAmount": bought["vnd"],
                "accountNumber": "0000000009"}  # fmt: skip
        assert (await report(client, **paid)).status_code == 200
        assert (await billing_of(client, s.project["id"]))["plan"] == "plus"


async def test_a_test_order_is_paid_by_the_transfer_sepay_sandbox_reports(harness: Harness):
    known = [("MBBank", "0000000007", "TRAN THI B")]
    sent: dict[str, dict] = {}  # by idempotency key, as SePay keeps them

    def sandbox(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "userapi-sandbox.sepay.vn"
        if request.headers["authorization"] != "Bearer sandbox-token":
            return httpx.Response(401, json={"status": "error"})
        if request.method == "GET":
            rows = [{"id": f"id-{n}", "bank_short_name": b, "account_number": n,
                     "account_holder_name": h} for b, n, h in known]  # fmt: skip
            return httpx.Response(200, json={"status": "success", "data": rows})
        sent[request.headers["x-idempotency-key"]] = json.loads(request.content)
        return httpx.Response(201, json={"status": "success", "data": {"xid": "t1"}})

    harness.app.state.sepay_transport = httpx.MockTransport(sandbox)
    async with harness.client() as client, harness.client() as phone:
        s = await study(harness, client)
        await become_admin(harness, s)
        url = "/api/v1/admin/billing/payment-account"
        body = {"enabled": True, "test_mode": True, "bank": "ACB", "account_number": ACCOUNT,
                "webhook_secret": SECRET}  # fmt: skip

        async def save(**change):
            return await client.put(url, json=body | change, headers=s.headers)

        assert code(await save()) == (422, "SANDBOX_REFUSED")
        assert code(await save(sandbox_token="another-token")) == (422, "SANDBOX_REFUSED")
        saved = await save(sandbox_token="sandbox-token")
        assert saved.status_code == 200, saved.text
        assert "sandbox-token" not in saved.text
        kept = saved.json()["data"]
        assert (kept["bank"], kept["account_number"], kept["account_name"]) == known[0]
        assert kept["secret_saved"] and kept["sandbox_token_saved"]
        known.append(("ACB", "0000000008", None))
        assert code(await save()) == (422, "SANDBOX_ACCOUNT_UNKNOWN")

        bought = await order(client, s, "plus")
        assert bought["test_mode"] is True
        page = f"/api/v1/billing/test-payments/{bought['code']}"
        assert (await phone.post(page + "X")).status_code == 404
        seen = {
            "status": "pending", "product": "plus", "credits": 3, "vnd": 550_000,
            "code": bought["code"], "bank": "MBBank",
            "account_number": "0000000007", "account_name": "TRAN THI B",
        }  # fmt: skip
        assert (await phone.get(page)).json()["data"] == seen
        for _ in range(2):
            assert (await phone.post(page)).json()["data"]["status"] == "pending"
        assert list(sent.values()) == [
            {"type": "payment_in", "amount": 550_000, "bank_account_xid": "id-0000000007",
             "overrides": {"content": bought["code"]}}
        ]  # fmt: skip
        assert (await billing_of(client, s.project["id"]))["credits_left"] == 1

        await report(
            client, content=bought["code"], transferAmount=550_000, accountNumber="0000000007"
        )
        assert (await phone.get(page)).json()["data"]["status"] == "paid"
        assert (await billing_of(client, s.project["id"]))["credits_left"] == 4

        late = (await order(client, s, "pro"))["code"]
        async with harness.factory() as db:
            row = await db.scalar(select(PaymentOrder).where(PaymentOrder.code == late))
            row.expires_at = row.created_at
            await db.commit()
        answer = await phone.post(f"/api/v1/billing/test-payments/{late}")
        assert answer.json()["data"]["status"] == "expired"
        assert len(sent) == 1

        off = await save(test_mode=False, bank="MBBank", account_number="0000000007")
        assert off.status_code == 200
        assert (await phone.get(page)).status_code == 404
        assert (await phone.post(page)).status_code == 404


async def notes(client, kind: str) -> list[str]:
    response = await client.get("/api/v1/notifications", params={"kind": kind})
    assert response.status_code == 200, response.text
    return [item["note"] for item in response.json()["data"]]


async def test_managers_are_told_and_the_activity_keeps_what_was_bought_and_used(sepay: Harness):
    async with sepay.client() as client:
        s = await study(sepay, client)
        bought = await order(client, s, "pro")
        await report(client, code=bought["code"], transferAmount=bought["vnd"])
        assert await notes(client, "studies_added") == ["bought: pro: 7"]

        await become_admin(sepay, s)
        settings = (await client.get("/api/v1/admin/settings")).json()["data"]
        settings["billing"]["enabled"] = True
        saved = await client.put("/api/v1/admin/settings", json=settings, headers=s.headers)
        assert saved.status_code == 200, saved.text
        async with sepay.factory() as db:
            for grant in await db.scalars(select(CreditGrant)):
                grant.used = grant.amount - (1 if grant.kind == "free" else 0)
            (await db.scalar(select(CreditGrant).where(CreditGrant.kind == "pro"))).used = 6
            await db.commit()
        for name in ("First", "Second"):
            ws = await workspace(client, s, "question", name)
            assert (await start(client, s, ws)).status_code == 201
        assert sorted(await notes(client, "studies_low")) == ["0", "1"]

        given = await client.post(
            f"/api/v1/admin/billing/projects/{s.project['id']}/grants",
            json={"product": "topup", "credits": 2, "reason": "Trial"},
            headers=s.headers,
        )
        assert given.status_code == 201, given.text
        assert "given: topup: 2: Trial" in await notes(client, "studies_added")

        activity = await client.get(
            f"{PROJECTS}/{s.project['id']}/activity", params={"category": "billing"}
        )
        assert [item["summary"] for item in activity.json()["data"]] == [
            "gave 2 studies (Trial)",
            "used a study for “A study”, 0 left",
            "used a study for “A study”, 1 left",
            "bought Pro: 7 studies for 1,250,000 VND",
        ]


async def test_a_plan_about_to_end_is_told_once_for_each_end(sepay: Harness):
    async with sepay.client() as client:
        s = await study(sepay, client)
        bought = await order(client, s, "plus")
        await report(client, code=bought["code"], transferAmount=bought["vnd"])

        async def remind() -> int:
            async with sepay.factory() as db:
                told = await remind_of_ending(db)
                await db.commit()
            return told

        async def ends_in(days: int) -> None:
            async with sepay.factory() as db:
                grant = await db.scalar(select(CreditGrant).where(CreditGrant.kind == "plus"))
                grant.expires_at = datetime.now(UTC) + timedelta(days=days)
                await db.commit()

        assert await remind() == 0
        await ends_in(2)
        assert (await remind(), await remind()) == (1, 0)
        assert [note.split(": ")[0] for note in await notes(client, "plan_ending")] == ["3"]
        # a month more, and the new end is told of too
        again = await order(client, s, "plus")
        await report(client, id=2, code=again["code"], transferAmount=again["vnd"])
        assert await remind() == 0
        async with sepay.factory() as db:
            for grant in await db.scalars(select(CreditGrant).where(CreditGrant.kind == "plus")):
                grant.expires_at = datetime.now(UTC) + timedelta(days=1)
            await db.commit()
        assert (await remind(), await remind()) == (1, 0)


async def test_an_admin_finds_every_project_with_its_plan(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        url = "/api/v1/admin/billing/projects"
        assert (await client.get(url)).status_code == 403
        await become_admin(harness, s)
        await create_project(client, s.session, name="Zebra 100%")
        found = (await client.get(url)).json()
        assert found["meta"]["pagination"]["total"] == 2
        assert [(p["plan"], p["credits_left"]) for p in found["data"]] == [("free", 1), ("free", 0)]
        only = (await client.get(url, params={"q": "0%"})).json()["data"]
        assert [p["name"] for p in only] == ["Zebra 100%"]
