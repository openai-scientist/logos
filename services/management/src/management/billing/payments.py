"""Payment by bank transfer: an order with a code, and the transfers SePay reports.

Only a report signed by SePay gives credits, once for each order, for its exact code and amount.
Anything else is kept for an admin: the money did arrive."""

import hashlib
import hmac
import re
import secrets
import time
from datetime import UTC, datetime, timedelta
from urllib.parse import urlencode
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession

from management.audit.service import record_audit
from management.billing.models import PaymentAccount, PaymentOrder, PaymentTransaction
from management.billing.settings import Product, load_billing
from management.billing.wallet import give
from management.core.clock import as_utc
from management.infra.secret_box import SecretBox, SecretBoxError
from management.projects.models import Project

ORDER_MINUTES = 5
#: A report signed longer ago than this, or as far in the future, is refused.
SIGNED_WITHIN_SECONDS = 300
#: The structure set in SePay: LOGOS and 8 letters or digits. Without the ones that look alike.
LETTERS = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
#: The reason of credits that a sandbox transfer paid for: no money came in.
TEST_PAYMENT = "Test payment"
CODE = re.compile(r"LOGOS[A-Z0-9]{8}")


class SepayReport(BaseModel):
    """The part of SePay's webhook that is read."""

    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    id: int
    account: str | None = Field(None, alias="accountNumber")
    sub_account: str | None = Field(None, alias="subAccount")
    code: str | None = None
    content: str | None = None
    direction: str = Field(alias="transferType")
    amount: int = Field(alias="transferAmount")
    reference: str | None = Field(None, alias="referenceCode", max_length=200)


async def account_of(db: AsyncSession) -> PaymentAccount | None:
    return await db.get(PaymentAccount, 1)


def secrets_of(box: SecretBox | None, account: PaymentAccount | None) -> dict[str, str]:
    """What is saved sealed: `secret` signs the webhook, `sandbox_token` opens SePay's sandbox.
    Empty when nothing is saved or the server can no longer open it."""
    if box is None or account is None or not account.secret_encrypted:
        return {}
    try:
        return box.open(account.secret_encrypted)
    except SecretBoxError:
        return {}


def selling(box: SecretBox | None, account: PaymentAccount | None) -> bool:
    saved = secrets_of(box, account)
    if account is None or not account.enabled or not saved.get("secret"):
        return False
    return not account.test_mode or bool(saved.get("sandbox_token"))


def qr_url(account: PaymentAccount, order: PaymentOrder) -> str:
    query = {
        "acc": account.number,
        "bank": account.bank,
        "amount": order.vnd,
        "des": order.code,
    }
    return f"https://qr.sepay.vn/img?{urlencode(query)}"


async def open_order(
    db: AsyncSession, project_id: UUID, user_id: UUID, product: Product
) -> PaymentOrder:
    """The order to pay now: the one still waiting when nothing about it changed, or a new one.
    The caller holds the project lock."""
    billing = await load_billing(db)
    credits, vnd = billing.offer(product)
    now = datetime.now(UTC)
    waiting = await db.scalar(
        select(PaymentOrder)
        .where(
            PaymentOrder.project_id == project_id,
            PaymentOrder.user_id == user_id,
            PaymentOrder.product == product,
            PaymentOrder.status == "pending",
            PaymentOrder.expires_at > now,
            PaymentOrder.vnd == vnd,
            PaymentOrder.credits == credits,
        )
        .limit(1)
    )
    if waiting is not None:
        return waiting
    order = PaymentOrder(
        code="LOGOS" + "".join(secrets.choice(LETTERS) for _ in range(8)),
        project_id=project_id, user_id=user_id, product=product, credits=credits, vnd=vnd,
        status="pending", created_at=now, expires_at=now + timedelta(minutes=ORDER_MINUTES),
    )  # fmt: skip
    db.add(order)
    await db.flush()
    return order


def status_of(order: PaymentOrder) -> str:
    if order.status == "pending" and as_utc(order.expires_at) <= datetime.now(UTC):
        return "expired"
    return order.status


def signed_by_sepay(secret: str, body: bytes, timestamp: str, signature: str) -> bool:
    if not timestamp.isascii() or not timestamp.isdigit():
        return False
    if abs(time.time() - int(timestamp)) > SIGNED_WITHIN_SECONDS:
        return False
    digest = hmac.new(secret.encode(), timestamp.encode() + b"." + body, hashlib.sha256)
    return hmac.compare_digest(f"sha256={digest.hexdigest()}".encode(), signature.encode())


async def receive(db: AsyncSession, account: PaymentAccount, report: SepayReport) -> None:
    """Keep the transfer and, when it pays an order, give its credits."""
    if report.direction != "in" or account.number not in (
        report.account,
        report.sub_account,
    ):
        return
    insert = pg_insert if db.bind.dialect.name == "postgresql" else sqlite_insert
    new = await db.scalar(
        insert(PaymentTransaction)
        .values(id=report.id, amount=report.amount, content=report.content or "",
                reference=report.reference, outcome="no_order", received_at=datetime.now(UTC))
        .on_conflict_do_nothing(index_elements=["id"])
        .returning(PaymentTransaction.id)
    )  # fmt: skip
    if new is None:
        return  # reported before
    found = CODE.search((report.code or "").upper()) or CODE.search((report.content or "").upper())
    if found is None:
        return
    order = await order_of(db, found.group())
    if order is None:
        return
    order = await _locked(db, order)
    if order is None:
        return  # its project was deleted since; an admin sees the transfer
    transfer = await db.get(PaymentTransaction, report.id)
    transfer.order_id = order.id
    if order.status == "paid":
        transfer.outcome = "paid_before"
    elif order.vnd != report.amount:
        transfer.outcome = "wrong_amount"
    else:
        transfer.outcome = "credited"
        await _pay(db, order, reason=TEST_PAYMENT if account.test_mode else None)
    await db.flush()


async def order_of(db: AsyncSession, code: str) -> PaymentOrder | None:
    return await db.scalar(select(PaymentOrder).where(PaymentOrder.code == code))


async def _locked(db: AsyncSession, order: PaymentOrder) -> PaymentOrder | None:
    """The order as it is now, or None when its project is gone. The project is locked first, as
    every other change of a wallet does."""
    project = await db.scalar(
        select(Project.id).where(Project.id == order.project_id).with_for_update(key_share=True)
    )
    if project is None:
        return None
    return await db.scalar(
        select(PaymentOrder)
        .where(PaymentOrder.id == order.id)
        .with_for_update()
        .execution_options(populate_existing=True)
    )


async def _pay(db: AsyncSession, order: PaymentOrder, *, reason: str | None = None) -> None:
    order.status, order.paid_at = "paid", datetime.now(UTC)
    await give(
        db, order.project_id, order.product, order.credits,
        user_id=order.user_id, order_id=order.id, reason=reason,
    )  # fmt: skip
    details = {"product": order.product, "credits": order.credits, "vnd": order.vnd}
    record_audit(
        db,
        actor_user_id=order.user_id,
        action="billing.order_paid",
        resource_type="payment_order",
        resource_id=order.id,
        project_id=order.project_id,
        details=details | ({"note": reason} if reason else {}),
    )
