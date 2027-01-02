"""What the plans brought in, beside what the model tokens of the same days cost."""

from collections import Counter
from datetime import UTC, date, datetime, timedelta
from typing import Literal
from uuid import UUID

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel, Field
from sqlalchemy import BigInteger, cast, extract, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.service import require_platform_admin
from management.billing.models import CreditGrant, PaymentOrder, PaymentTransaction, StudyCredit
from management.billing.payments import TEST_PAYMENT
from management.core.clock import as_utc
from management.core.errors import APIError
from management.core.responses import ApiResponse, ok
from management.core.sessions import Principal
from management.db.session import get_db
from management.projects.models import Project
from management.research.models import CostEntry
from management.research.platform_settings import load_platform_settings

router = APIRouter(tags=["billing"])
DAY_SECONDS = 24 * 60 * 60
#: A longer window is told by the month.
MOST_DAYS = 92
MOST_PROJECTS = 100
EPOCH = date(1970, 1, 1)


class Money(BaseModel):
    revenue_vnd: int = Field(description="Transfers that were credited or settled by hand")
    tokens: int = Field(description="Model tokens (input + output), whoever used them")
    ai_cost_vnd: int | None = Field(description="Estimated; null while no token price is entered")
    profit_vnd: int | None = Field(description="Revenue less the estimated AI cost")


class RevenuePeriod(Money):
    start: date = Field(description="The day, or the first day of the month")


class RevenueProduct(BaseModel):
    product: Literal["plus", "pro", "topup", "by_hand"] = Field(
        description="`by_hand`: a transfer an administrator settled"
    )
    payments: int
    revenue_vnd: int


class RevenueProject(Money):
    project_id: str | None = Field(description="Null: transfers that were settled by hand")
    name: str | None = Field(description="Null: the project was deleted")


class RevenueOut(Money):
    payments: int
    studies_sold: int
    studies_started: int
    test_payments: int = Field(description="Sandbox payments of the window, counted or not")
    test_vnd: int
    usd_per_million_tokens: float
    vnd_per_usd: int = Field(description="Today's rate, used for the AI cost")
    unit: Literal["day", "month"]
    periods: list[RevenuePeriod] = Field(description="Days or months with nothing included")
    products: list[RevenueProduct] = Field(description="Most revenue first")
    projects: list[RevenueProject] = Field(
        description=f"Most revenue first, then most tokens; at most {MOST_PROJECTS}"
    )


@router.get(
    "/admin/billing/revenue",
    response_model=ApiResponse[RevenueOut],
    summary="Revenue, estimated AI cost and profit",
    description=(
        "Platform Admin only. Revenue is the money of transfers by when they arrived; a transfer "
        "that still waits for an administrator is not in it. Sandbox payments count only with "
        "`include_tests`. The AI cost is tokens at the average price of the Platform settings."
    ),
)
async def revenue(
    from_time: datetime | None = Query(
        default=None, alias="from", description="Inclusive, ISO-8601 with a timezone offset"
    ),
    to_time: datetime | None = Query(
        default=None, alias="to", description="Inclusive, ISO-8601 with a timezone offset"
    ),
    utc_offset: int = Query(
        default=0, ge=-840, le=840, description="Minutes east of UTC, to tell where a day starts"
    ),
    include_tests: bool = Query(default=False),
    _: Principal = Depends(require_platform_admin),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[RevenueOut]:
    if any(value is not None and value.utcoffset() is None for value in (from_time, to_time)):
        raise APIError(422, "TIMEZONE_REQUIRED", "Time filters must include a timezone")
    if from_time is not None and to_time is not None and from_time > to_time:
        raise APIError(422, "INVALID_TIME_RANGE", "The 'from' filter must not be after 'to'")

    def within(column) -> list:
        return ([column >= from_time] if from_time else []) + (
            [column <= to_time] if to_time else []
        )

    def day_of(moment: datetime) -> date:
        return (as_utc(moment) + timedelta(minutes=utc_offset)).date()

    settings = await load_platform_settings(db)
    price, rate = settings.usd_per_million_tokens, settings.billing.vnd_per_usd

    def money(income: int, tokens: int) -> dict:
        cost = round(tokens / 1_000_000 * price * rate) if price else None
        return {
            "revenue_vnd": income,
            "tokens": tokens,
            "ai_cost_vnd": cost,
            "profit_vnd": None if cost is None else income - cost,
        }

    transfers = await db.execute(
        select(PaymentTransaction, PaymentOrder, CreditGrant.reason)
        .outerjoin(
            PaymentOrder,
            (PaymentOrder.id == PaymentTransaction.order_id)
            & (PaymentTransaction.outcome == "credited"),
        )
        .outerjoin(CreditGrant, CreditGrant.order_id == PaymentOrder.id)
        .where(
            PaymentTransaction.outcome.in_(("credited", "settled")),
            *within(PaymentTransaction.received_at),
        )
    )
    by_day: Counter[date] = Counter()
    by_project: Counter[UUID | None] = Counter()
    by_product: Counter[str] = Counter()
    payments: Counter[str] = Counter()
    studies_sold = test_payments = test_vnd = 0
    for transfer, order, reason in transfers:
        if reason == TEST_PAYMENT:
            test_payments += 1
            test_vnd += transfer.amount
            if not include_tests:
                continue
        product = order.product if order else "by_hand"
        by_day[day_of(transfer.received_at)] += transfer.amount
        by_project[order.project_id if order else None] += transfer.amount
        by_product[product] += transfer.amount
        payments[product] += 1
        studies_sold += order.credits if order else 0

    day = (cast(extract("epoch", CostEntry.occurred_at), BigInteger) + utc_offset * 60) // (
        DAY_SECONDS
    )
    day = day.label("day")
    used = await db.execute(
        select(
            CostEntry.project_id, day, func.sum(CostEntry.input_tokens + CostEntry.output_tokens)
        )
        .where(*within(CostEntry.occurred_at))
        .group_by(CostEntry.project_id, day)
    )
    tokens_by_day: Counter[date] = Counter()
    tokens_by_project: Counter[UUID | None] = Counter()
    for project_id, number, amount in used:
        tokens_by_day[EPOCH + timedelta(days=int(number))] += int(amount)
        tokens_by_project[project_id] += int(amount)

    last = day_of(to_time or datetime.now(UTC))
    first = day_of(from_time) if from_time else min([*by_day, *tokens_by_day, last])
    unit: Literal["day", "month"] = "day" if (last - first).days < MOST_DAYS else "month"

    def period_of(value: date) -> date:
        return value if unit == "day" else value.replace(day=1)

    # Every period is there, also one with nothing in it.
    income = Counter({period_of(first + timedelta(n)): 0 for n in range((last - first).days + 1)})
    spent: Counter[date] = Counter()
    for value, amount in by_day.items():
        income[period_of(value)] += amount
    for value, amount in tokens_by_day.items():
        spent[period_of(value)] += amount

    ranked = sorted(
        {*by_project, *tokens_by_project},
        key=lambda p: (-by_project[p], -tokens_by_project[p], str(p)),
    )[:MOST_PROJECTS]
    named = await db.execute(
        select(Project.id, Project.name).where(Project.id.in_([p for p in ranked if p]))
    )
    names = {project_id: name for project_id, name in named}
    started = await db.scalar(
        select(func.count()).select_from(StudyCredit).where(*within(StudyCredit.created_at))
    )
    return ok(
        RevenueOut(
            **money(by_day.total(), tokens_by_day.total()),
            payments=payments.total(),
            studies_sold=studies_sold,
            studies_started=int(started or 0),
            test_payments=test_payments,
            test_vnd=test_vnd,
            usd_per_million_tokens=price,
            vnd_per_usd=rate,
            unit=unit,
            periods=[
                RevenuePeriod(start=start, **money(income[start], spent[start]))
                for start in sorted({*income, *spent})
            ],
            products=[
                RevenueProduct(product=p, payments=payments[p], revenue_vnd=amount)
                for p, amount in by_product.most_common()
            ],
            projects=[
                RevenueProject(
                    project_id=str(p) if p else None,
                    name=names.get(p),
                    **money(by_project[p], tokens_by_project[p]),
                )
                for p in ranked
            ],
        )
    )
