"""Revenue, the estimated AI cost and the profit an admin sees."""

from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

from management.billing.models import CreditGrant, PaymentOrder, PaymentTransaction
from management.research.models import CostEntry
from tests.helpers.harness import Harness
from tests.integration.billing.test_project_credits import become_admin
from tests.integration.workspace.helpers import study

URL = "/api/v1/admin/billing/revenue"
NOON = datetime(2027, 1, 10, 12, tzinfo=UTC)


def paid(number: int, project_id, product: str, vnd: int, at: datetime, reason=None) -> list:
    order = PaymentOrder(
        id=uuid4(), code=f"LOGOS{number}", project_id=project_id, user_id=uuid4(),
        product=product, credits=3, vnd=vnd, status="paid",
        expires_at=at, paid_at=at,
    )  # fmt: skip
    return [
        order,
        CreditGrant(
            project_id=project_id, kind=product, amount=3, order_id=order.id, reason=reason
        ),
        PaymentTransaction(
            id=number, amount=vnd, content="", order_id=order.id, outcome="credited", received_at=at
        ),
    ]


def used(project_id, tokens: int, at: datetime) -> CostEntry:
    source = uuid4()
    return CostEntry(
        project_id=project_id, source="workspace", source_id=source, source_key=str(source),
        provider="p", model="m", input_tokens=tokens, output_tokens=0, occurred_at=at,
    )  # fmt: skip


async def test_revenue_cost_and_profit_of_a_window(harness: Harness):
    async with harness.client() as client:
        s = await study(harness, client)
        assert (await client.get(URL)).status_code == 403
        await become_admin(harness, s)
        project_id, gone = UUID(s.project["id"]), uuid4()
        async with harness.factory() as db:
            late = NOON.replace(hour=20)  # the next day in Vietnam
            db.add_all(paid(1, project_id, "plus", 550_000, late))
            db.add_all(paid(2, project_id, "pro", 1_250_000, NOON, "Test payment"))
            db.add_all(paid(3, project_id, "plus", 550_000, NOON - timedelta(days=60)))
            for number, outcome in ((4, "settled"), (5, "wrong_amount")):
                db.add(PaymentTransaction(
                    id=number, amount=100_000, content="", outcome=outcome, received_at=NOON
                ))  # fmt: skip
            db.add_all([used(project_id, 2_000_000, late), used(gone, 1_000_000, NOON)])
            await db.commit()

        window = {"from": "2027-01-09T17:00:00Z", "to": "2027-01-12T16:59:59Z", "utc_offset": 420}

        async def read(**change) -> dict:
            response = await client.get(URL, params=window | change)
            assert response.status_code == 200, response.text
            return response.json()["data"]

        seen = await read()
        assert (seen["revenue_vnd"], seen["payments"], seen["studies_sold"]) == (650_000, 2, 3)
        assert (seen["test_payments"], seen["test_vnd"]) == (1, 1_250_000)
        # nobody entered a token price: the profit is unknown, not the whole revenue
        assert (seen["tokens"], seen["ai_cost_vnd"], seen["profit_vnd"]) == (3_000_000, None, None)
        assert (await read(include_tests=True))["revenue_vnd"] == 1_900_000

        settings = (await client.get("/api/v1/admin/settings")).json()["data"]
        saved = await client.put(
            "/api/v1/admin/settings",
            json=settings | {"usd_per_million_tokens": 2},
            headers=s.headers,
        )
        assert saved.status_code == 200, saved.text
        seen = await read()
        assert (seen["ai_cost_vnd"], seen["profit_vnd"]) == (157_200, 492_800)
        assert [(p["start"], p["revenue_vnd"], p["ai_cost_vnd"]) for p in seen["periods"]] == [
            ("2027-01-10", 100_000, 52_400),
            ("2027-01-11", 550_000, 104_800),
            ("2027-01-12", 0, 0),
        ]
        assert [(p["product"], p["revenue_vnd"]) for p in seen["products"]] == [
            ("plus", 550_000), ("by_hand", 100_000),
        ]  # fmt: skip
        assert [(p["project_id"], p["name"], p["profit_vnd"]) for p in seen["projects"]] == [
            (str(project_id), s.project["name"], 445_200),
            (None, None, 100_000),
            (str(gone), None, -52_400),
        ]

        by_month = await read(**{"from": "2026-09-30T17:00:00Z"})
        assert by_month["unit"] == "month"
        assert [p["revenue_vnd"] for p in by_month["periods"]] == [0, 550_000, 0, 650_000]
        assert (await client.get(URL, params={"from": "2027-01-01T00:00:00"})).status_code == 422
