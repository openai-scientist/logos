"""A project's plan and credits, buying more, and what an admin does by hand."""

from datetime import datetime
from typing import Literal, get_args
from uuid import UUID

from fastapi import APIRouter, Depends, Query, Request
from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from management.access.service import (
    ensure_writable_project,
    get_project,
    require_platform_admin,
    require_project_access,
)
from management.audit.service import record_audit
from management.billing import payments, wallet
from management.billing.models import PaymentAccount, PaymentOrder, PaymentTransaction
from management.billing.sepay_sandbox import Sandbox, SandboxError
from management.billing.settings import Product, load_billing
from management.core.clock import as_utc
from management.core.errors import APIError
from management.core.responses import ApiResponse, ErrorResponse, ok, paginated
from management.core.sessions import (
    Principal,
    ensure_recent_auth,
    require_active_csrf,
    require_active_principal,
)
from management.db.session import get_db
from management.projects.models import Project

router = APIRouter(tags=["billing"])
OUTSIDE = {
    404: {"model": ErrorResponse, "description": "The project does not exist or is not yours"}
}


class GrantItem(BaseModel):
    kind: Literal["plus", "pro", "free", "topup"]
    amount: int
    used: int
    expires_at: datetime | None = Field(description="Null: these credits never end")


class ProductItem(BaseModel):
    product: Product
    credits: int
    vnd: int


class ProjectBilling(BaseModel):
    enabled: bool = Field(description="False: credits stop nothing yet")
    plan: Literal["free", "plus", "pro"] = Field(
        description="The largest in force with credits left"
    )
    plan_ends_at: datetime | None = Field(description="Months paid ahead included")
    credits_left: int = Field(description="One credit is one whole study")
    credits_total: int = Field(description="What the credits in force were when given")
    grants: list[GrantItem] = Field(description="In the order they are spent")
    products: list[ProductItem]
    payment_on: bool = Field(description="False: an administrator adds credits by hand")


class OrderIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    product: Product


class OrderOut(BaseModel):
    id: str
    status: Literal["pending", "paid", "expired"]
    product: Product
    credits: int
    vnd: int
    code: str = Field(description="What the transfer must say")
    bank: str
    account_number: str
    account_name: str | None
    qr_url: str
    expires_at: datetime
    paid_at: datetime | None
    test_mode: bool = Field(description="Paid in SePay's sandbox, without money")


class TestPayment(BaseModel):
    """An order as the test payment page shows it: nothing of the project or the buyer."""

    __test__ = False  # not a test class, whatever pytest makes of the name

    status: Literal["pending", "paid", "expired"]
    product: Product
    credits: int
    vnd: int
    code: str
    bank: str
    account_number: str
    account_name: str | None


class CreditGrantIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    product: Product
    credits: int | None = Field(None, gt=0, le=1_000, description="Null: what the product has")
    reason: str = Field(min_length=1, max_length=2000)
    transaction_id: int | None = Field(None, description="The unmatched transfer this settles")


class ProjectPlan(BaseModel):
    project_id: str
    name: str
    archived: bool
    plan: Literal["free", "plus", "pro"]
    plan_ends_at: datetime | None
    credits_left: int


class PaymentAccountIn(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    enabled: bool
    test_mode: bool = Field(
        False,
        description="Orders are paid in SePay's sandbox, into one of its accounts, without money",
    )
    bank: str = Field(pattern=r"^[A-Za-z0-9 ]{2,50}$", description="As SePay names it, as MBBank")
    account_number: str = Field(
        pattern=r"^[A-Za-z0-9]{4,50}$", description="The account or virtual account paid into"
    )
    account_name: str | None = Field(None, max_length=200)
    webhook_secret: SecretStr | None = Field(
        None, min_length=8, max_length=500, description="Null: keep the saved one"
    )
    sandbox_token: SecretStr | None = Field(
        None, min_length=8, max_length=2000, description="Null: keep the saved one"
    )


class PaymentAccountOut(BaseModel):
    enabled: bool
    test_mode: bool
    bank: str | None
    account_number: str | None
    account_name: str | None
    secret_saved: bool = Field(description="The secret itself is never returned")
    sandbox_token_saved: bool = Field(description="The token itself is never returned")
    secret_unreadable: bool = Field(description="Saved under another server key: save both again")
    updated_at: datetime | None


class TransferItem(BaseModel):
    id: int
    amount: int
    content: str
    reference: str | None
    outcome: str
    order_id: str | None
    project_id: str | None
    received_at: datetime


async def _billing_out(db: AsyncSession, request: Request, project_id: UUID) -> ProjectBilling:
    billing = await load_billing(db)
    grants = await wallet.active(db, project_id)
    plan, ends = wallet.plan_of(grants)
    return ProjectBilling(
        enabled=billing.enabled,
        plan=plan,
        plan_ends_at=ends,
        credits_left=wallet.left(grants),
        credits_total=sum(g.amount for g in grants),
        grants=[
            GrantItem(
                kind=g.kind,
                amount=g.amount,
                used=g.used,
                expires_at=as_utc(g.expires_at) if g.expires_at else None,
            )
            for g in grants
        ],
        products=[
            ProductItem(
                product=name,
                credits=billing.offer(name)[0],
                vnd=billing.offer(name)[1],
            )
            for name in get_args(Product)
        ],
        payment_on=payments.selling(request.app.state.secret_box, await payments.account_of(db)),
    )


def _order_out(account: PaymentAccount, order: PaymentOrder) -> OrderOut:
    return OrderOut(
        id=str(order.id),
        status=payments.status_of(order),
        product=order.product,
        credits=order.credits,
        vnd=order.vnd,
        code=order.code,
        bank=account.bank,
        account_number=account.number,
        account_name=account.holder,
        qr_url=payments.qr_url(account, order),
        expires_at=as_utc(order.expires_at),
        paid_at=as_utc(order.paid_at) if order.paid_at else None,
        test_mode=account.test_mode,
    )


@router.get(
    "/projects/{project_id}/billing",
    response_model=ApiResponse[ProjectBilling],
    summary="The project's plan and credits",
    description="For every member.",
    responses=OUTSIDE,
)
async def read_billing(
    project_id: UUID,
    request: Request,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[ProjectBilling]:
    await require_project_access(db, principal, project_id)
    return ok(await _billing_out(db, request, project_id))


@router.post(
    "/projects/{project_id}/billing/orders",
    response_model=ApiResponse[OrderOut],
    status_code=201,
    summary="Buy a month of Plus or Pro, or a single study",
    description=(
        "For a Project Manager. Show the QR, then read the order until it is `paid`. Asking again "
        "while an order waits returns the same one."
    ),
    responses={
        **OUTSIDE,
        403: {"model": ErrorResponse, "description": "Project Manager role is required"},
        503: {"model": ErrorResponse, "description": "Payment is off or not set up (PAYMENT_OFF)"},
    },
)
async def create_order(
    project_id: UUID,
    body: OrderIn,
    request: Request,
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[OrderOut]:
    project, _ = await require_project_access(db, principal, project_id, manage=True, lock=True)
    ensure_writable_project(project)
    account = await payments.account_of(db)
    if not payments.selling(request.app.state.secret_box, account):
        raise APIError(503, "PAYMENT_OFF", "Payment is not set up. Ask an administrator.")
    order = await payments.open_order(db, project_id, principal.user.id, body.product)
    return ok(_order_out(account, order))


@router.get(
    "/projects/{project_id}/billing/orders/{order_id}",
    response_model=ApiResponse[OrderOut],
    summary="Whether an order is paid",
    responses=OUTSIDE,
)
async def read_order(
    project_id: UUID,
    order_id: UUID,
    principal: Principal = Depends(require_active_principal),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[OrderOut]:
    await require_project_access(db, principal, project_id, manage=True)
    order = await db.get(PaymentOrder, order_id)
    if order is None or order.project_id != project_id:
        raise APIError(404, "NOT_FOUND", "Order was not found")
    return ok(_order_out(await payments.account_of(db), order))


@router.post(
    "/billing/sepay/webhook",
    response_model=ApiResponse[None],
    summary="A bank transfer, reported and signed by SePay",
    responses={
        401: {"model": ErrorResponse, "description": "Not signed by SePay, or too long ago"},
        503: {"model": ErrorResponse, "description": "Payment is not set up (PAYMENT_OFF)"},
    },
)
async def sepay_webhook(
    request: Request, db: AsyncSession = Depends(get_db, scope="function")
) -> ApiResponse[None]:
    account = await payments.account_of(db)
    secret = payments.secrets_of(request.app.state.secret_box, account).get("secret")
    if account is None or not secret:
        raise APIError(503, "PAYMENT_OFF", "Payment is not set up")
    body = await request.body()
    if not payments.signed_by_sepay(
        secret,
        body,
        request.headers.get("x-sepay-timestamp", ""),
        request.headers.get("x-sepay-signature", ""),
    ):
        raise APIError(401, "BAD_SIGNATURE", "The report is not signed by SePay")
    try:
        report = payments.SepayReport.model_validate_json(body)
    except ValidationError:
        raise APIError(422, "VALIDATION_FAILED", "This is not a SePay report") from None
    await payments.receive(db, account, report)
    return ok(None)


async def _test_order(db: AsyncSession, code: str) -> tuple[PaymentAccount, PaymentOrder]:
    account = await payments.account_of(db)
    order = await payments.order_of(db, code) if account and account.test_mode else None
    if account is None or order is None:
        raise APIError(404, "NOT_FOUND", "This test payment was not found")
    return account, order


def _test_out(account: PaymentAccount, order: PaymentOrder) -> TestPayment:
    return TestPayment(
        status=payments.status_of(order),
        product=order.product,
        credits=order.credits,
        vnd=order.vnd,
        code=order.code,
        bank=account.bank,
        account_number=account.number,
        account_name=account.holder,
    )


def _sandbox(request: Request, token: str) -> Sandbox:
    return Sandbox(token, getattr(request.app.state, "sepay_transport", None))


NO_TEST = {404: {"model": ErrorResponse, "description": "No such order, or test mode is off"}}


@router.get(
    "/billing/test-payments/{code}",
    response_model=ApiResponse[TestPayment],
    summary="The order a test QR opens",
    description="Without sign-in: the phone that scans it has none. Only while test mode is on.",
    responses=NO_TEST,
)
async def read_test_payment(
    code: str, db: AsyncSession = Depends(get_db, scope="function")
) -> ApiResponse[TestPayment]:
    return ok(_test_out(*await _test_order(db, code)))


@router.post(
    "/billing/test-payments/{code}",
    response_model=ApiResponse[TestPayment],
    summary="Pay a test order in SePay's sandbox, without money",
    description=(
        "Without sign-in, only while test mode is on. The order is paid when SePay reports the "
        "transfer to the webhook, so it is still `pending` here. Asking again sends nothing more."
    ),
    responses=NO_TEST
    | {502: {"model": ErrorResponse, "description": "SePay refused (SEPAY_UNAVAILABLE)"}},
)
async def confirm_test_payment(
    code: str, request: Request, db: AsyncSession = Depends(get_db, scope="function")
) -> ApiResponse[TestPayment]:
    account, order = await _test_order(db, code)
    if payments.status_of(order) == "pending":
        token = payments.secrets_of(request.app.state.secret_box, account).get("sandbox_token", "")
        try:
            await _sandbox(request, token).transfer(
                account.number, order.vnd, order.code, key=order.id
            )
        except SandboxError as exc:
            raise APIError(502, "SEPAY_UNAVAILABLE", str(exc)) from exc
    return ok(_test_out(account, order))


@router.post(
    "/admin/billing/projects/{project_id}/grants",
    response_model=ApiResponse[ProjectBilling],
    status_code=201,
    summary="Give a project a month of a plan or a single study by hand",
    description="Platform Admin only. With `transaction_id`, settles a transfer nobody matched.",
)
async def grant(
    project_id: UUID,
    body: CreditGrantIn,
    request: Request,
    _: Principal = Depends(require_platform_admin),
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[ProjectBilling]:
    await get_project(db, project_id, lock=True)
    billing = await load_billing(db)
    if body.transaction_id is not None:
        transfer = await db.scalar(
            select(PaymentTransaction)
            .where(PaymentTransaction.id == body.transaction_id)
            .with_for_update()
        )
        if transfer is None or transfer.outcome in ("credited", "settled"):
            raise APIError(409, "NOT_WAITING", "This transfer does not wait for an answer")
        transfer.outcome = "settled"
    given = await wallet.give(
        db,
        project_id,
        body.product,
        body.credits or billing.offer(body.product)[0],
        user_id=principal.user.id,
        reason=body.reason,
    )
    record_audit(
        db,
        actor_user_id=principal.user.id,
        action="billing.credits_given",
        resource_type="credit_grant",
        resource_id=given.id,
        project_id=project_id,
        request_id=getattr(request.state, "request_id", None),
        details={
            "product": body.product,
            "credits": given.amount,
            "transaction_id": body.transaction_id,
            "note": body.reason,
        },
    )
    return ok(await _billing_out(db, request, project_id))


@router.get(
    "/admin/billing/projects",
    response_model=ApiResponse[list[ProjectPlan]],
    summary="Every project's plan and the studies it has left",
    description="Platform Admin only. By name.",
)
async def list_project_plans(
    q: str | None = Query(default=None, max_length=120, description="In the project's name"),
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    _: Principal = Depends(require_platform_admin),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[ProjectPlan]]:
    found = select(Project.id, Project.name, Project.archived_at)
    if q and q.strip():
        found = found.where(Project.name.icontains(q.strip(), autoescape=True))
    total = int(await db.scalar(select(func.count()).select_from(found.subquery())) or 0)
    page = (
        await db.execute(
            found.order_by(func.lower(Project.name), Project.id).limit(limit).offset(offset)
        )
    ).all()
    grants = await wallet.active_of(db, [project_id for project_id, _, _ in page])
    items = []
    for project_id, name, archived_at in page:
        own = grants.get(project_id, [])
        plan, ends = wallet.plan_of(own)
        items.append(
            ProjectPlan(
                project_id=str(project_id),
                name=name,
                archived=archived_at is not None,
                plan=plan,
                plan_ends_at=ends,
                credits_left=wallet.left(own),
            )  # fmt: skip
        )
    return paginated(items, total=total, limit=limit, offset=offset)


def _account_out(request: Request, account: PaymentAccount | None) -> PaymentAccountOut:
    sealed = account is not None and bool(account.secret_encrypted)
    saved = payments.secrets_of(request.app.state.secret_box, account)
    return PaymentAccountOut(
        enabled=account is not None and account.enabled,
        test_mode=account is not None and account.test_mode,
        bank=account.bank if account else None,
        account_number=account.number if account else None,
        account_name=account.holder if account else None,
        secret_saved=bool(saved.get("secret")),
        sandbox_token_saved=bool(saved.get("sandbox_token")),
        secret_unreadable=sealed and not saved,
        updated_at=as_utc(account.updated_at) if account else None,
    )


@router.get(
    "/admin/billing/payment-account",
    response_model=ApiResponse[PaymentAccountOut],
    summary="The bank account that plans are paid to",
    description="Platform Admin only. Says whether a webhook secret is saved, never the secret.",
)
async def read_payment_account(
    request: Request,
    _: Principal = Depends(require_platform_admin),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[PaymentAccountOut]:
    return ok(_account_out(request, await payments.account_of(db)))


async def _use_sandbox_account(sandbox: Sandbox, account: PaymentAccount) -> None:
    """The bank account as SePay has it, so that the transfer it reports is for the one shown."""
    try:
        known = await sandbox.accounts()
    except SandboxError as exc:
        raise APIError(422, "SANDBOX_REFUSED", str(exc)) from exc
    if not known:
        raise APIError(422, "SANDBOX_REFUSED", "SePay's sandbox has no bank account in use")
    match = next((a for a in known if a.number == account.number), None)
    if match is None and len(known) > 1:
        numbers = ", ".join(a.number for a in known)
        raise APIError(
            422,
            "SANDBOX_ACCOUNT_UNKNOWN",
            f"Enter an account number SePay's sandbox has: {numbers}",
        )
    match = match or known[0]
    account.bank, account.number, account.holder = match.bank, match.number, match.holder


@router.put(
    "/admin/billing/payment-account",
    response_model=ApiResponse[PaymentAccountOut],
    summary="Set the bank account that plans are paid to",
    responses={
        403: {"model": ErrorResponse, "description": "Needs a recent sign-in (REAUTH_REQUIRED)"},
        422: {
            "model": ErrorResponse,
            "description": "On without a secret (SECRET_REQUIRED), or test mode without an account "
            "in SePay's sandbox (SANDBOX_REFUSED, SANDBOX_ACCOUNT_UNKNOWN)",
        },
        503: {"model": ErrorResponse, "description": "The server cannot encrypt secrets"},
    },
)
async def put_payment_account(
    body: PaymentAccountIn,
    request: Request,
    _: Principal = Depends(require_platform_admin),
    principal: Principal = Depends(require_active_csrf),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[PaymentAccountOut]:
    ensure_recent_auth(request, principal)
    box = request.app.state.secret_box
    account = await payments.account_of(db)
    if account is None:
        account = PaymentAccount(id=1)
        db.add(account)
    account.enabled, account.bank = body.enabled, body.bank
    account.test_mode = body.test_mode
    account.number, account.holder = body.account_number, body.account_name or None
    account.updated_by_user_id = principal.user.id
    given = {"secret": body.webhook_secret, "sandbox_token": body.sandbox_token}
    new = {name: value.get_secret_value() for name, value in given.items() if value is not None}
    saved = payments.secrets_of(box, account) | new
    if new:
        if box is None:
            raise APIError(503, "SECRET_KEY_NOT_CONFIGURED", "Secret encryption is not configured")
        account.secret_encrypted = box.seal(saved)
    if body.enabled and not saved.get("secret"):
        raise APIError(
            422, "SECRET_REQUIRED", "Enter the webhook secret from SePay to turn payment on"
        )
    if body.test_mode:
        await _use_sandbox_account(_sandbox(request, saved.get("sandbox_token", "")), account)
    await db.flush()
    record_audit(
        db,
        actor_user_id=principal.user.id,
        action="billing.payment_account_updated",
        resource_type="payment_account",
        resource_id="1",
        request_id=getattr(request.state, "request_id", None),
        details={
            "enabled": account.enabled,
            "test_mode": account.test_mode,
            "bank": account.bank,
            "account_ends_with": account.number[-4:],
            "secret_replaced": body.webhook_secret is not None,
            "sandbox_token_replaced": body.sandbox_token is not None,
        },
    )
    return ok(_account_out(request, account))


@router.get(
    "/admin/billing/transfers",
    response_model=ApiResponse[list[TransferItem]],
    summary="Transfers that arrived and gave no credits",
    description=(
        "Platform Admin only, the latest 100: no order has the code (`no_order`), another amount "
        "(`wrong_amount`), or the order was paid already (`paid_before`)."
    ),
)
async def waiting_transfers(
    _: Principal = Depends(require_platform_admin),
    db: AsyncSession = Depends(get_db, scope="function"),
) -> ApiResponse[list[TransferItem]]:
    rows = await db.execute(
        select(PaymentTransaction, PaymentOrder.project_id)
        .outerjoin(PaymentOrder, PaymentOrder.id == PaymentTransaction.order_id)
        .where(PaymentTransaction.outcome.not_in(("credited", "settled")))
        .order_by(PaymentTransaction.received_at.desc())
        .limit(100)
    )
    return ok(
        [
            TransferItem(
                id=t.id,
                amount=t.amount,
                content=t.content,
                reference=t.reference,
                outcome=t.outcome,
                order_id=str(t.order_id) if t.order_id else None,
                project_id=str(project_id) if project_id else None,
                received_at=as_utc(t.received_at),
            )
            for t, project_id in rows.all()
        ]
    )
