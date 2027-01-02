from datetime import UTC, datetime
from uuid import UUID, uuid4

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    DateTime,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column

from management.db.base import Base


def _now() -> datetime:
    return datetime.now(UTC)


# No foreign keys in this file: a financial record outlives its project and its people.
class CreditGrant(Base):
    """Credits a project was given: what they were for, how many are spent, when they end."""

    __tablename__ = "credit_grants"
    __table_args__ = (
        CheckConstraint("kind IN ('plus', 'pro', 'free', 'topup')", name="ck_credit_grants_kind"),
        CheckConstraint("used >= 0 AND used <= amount", name="ck_credit_grants_used"),
        UniqueConstraint("order_id", name="uq_credit_grants_order"),
        # One person gets the Free credits once, however many projects they make.
        Index(
            "uq_credit_grants_free",
            "user_id",
            unique=True,
            postgresql_where=text("kind = 'free'"),
            sqlite_where=text("kind = 'free'"),
        ),
        Index("ix_credit_grants_project", "project_id"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    project_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    kind: Mapped[str] = mapped_column(String(16), nullable=False)
    amount: Mapped[int] = mapped_column(BigInteger, nullable=False)
    used: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0)
    # Empty: they never end.
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # When the Project Managers were told that they end soon; empty again once they last longer.
    reminded_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # Who made the project, paid, or (an admin) gave them.
    user_id: Mapped[UUID | None] = mapped_column(Uuid(as_uuid=True))
    # The order that paid for them; empty for Free credits and for what an admin gave.
    order_id: Mapped[UUID | None] = mapped_column(Uuid(as_uuid=True))
    reason: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_now
    )


class StudyCredit(Base):
    """A credit a study took. It stays with the study until a Question Run completes: one that
    failed or was stopped leaves it to the next Question Run of the project."""

    __tablename__ = "study_credits"
    __table_args__ = (
        UniqueConstraint("run_id", name="uq_study_credits_run"),
        Index("ix_study_credits_project", "project_id"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    project_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    grant_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    # The Question Run that holds it now.
    run_id: Mapped[str] = mapped_column(String(64), nullable=False)
    user_id: Mapped[UUID | None] = mapped_column(Uuid(as_uuid=True))
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_now
    )


class PaymentAccount(Base):
    """The bank account transfers go to and the secret SePay signs its reports with. One row."""

    __tablename__ = "payment_account"
    __table_args__ = (CheckConstraint("id = 1", name="ck_payment_account_one"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=False, default=1)
    # Off: nothing is sold. Transfers for orders already open still count.
    enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    # On: an order is paid in SePay's sandbox, from a page its QR opens. For a demonstration.
    test_mode: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    # As SePay names the bank, such as MBBank.
    bank: Mapped[str] = mapped_column(String(50), nullable=False)
    # The account, or the virtual account, that the QR pays into.
    number: Mapped[str] = mapped_column(String(50), nullable=False)
    holder: Mapped[str | None] = mapped_column(String(200))
    # The webhook secret and the sandbox token, sealed with CONNECTION_SECRET_KEY; never returned.
    secret_encrypted: Mapped[str | None] = mapped_column(Text)
    updated_by_user_id: Mapped[UUID | None] = mapped_column(Uuid(as_uuid=True))
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_now, onupdate=_now
    )


class PaymentOrder(Base):
    """What a Project Manager chose to buy, at the price and rate of that moment."""

    __tablename__ = "payment_orders"
    __table_args__ = (
        CheckConstraint("product IN ('plus', 'pro', 'topup')", name="ck_payment_orders_product"),
        CheckConstraint("status IN ('pending', 'paid')", name="ck_payment_orders_status"),
        UniqueConstraint("code", name="uq_payment_orders_code"),
        Index("ix_payment_orders_project", "project_id"),
    )

    id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), primary_key=True, default=uuid4)
    # What the transfer must say.
    code: Mapped[str] = mapped_column(String(32), nullable=False)
    project_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    user_id: Mapped[UUID] = mapped_column(Uuid(as_uuid=True), nullable=False)
    product: Mapped[str] = mapped_column(String(16), nullable=False)
    credits: Mapped[int] = mapped_column(BigInteger, nullable=False)
    vnd: Mapped[int] = mapped_column(BigInteger, nullable=False)
    status: Mapped[str] = mapped_column(String(16), nullable=False, default="pending")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_now
    )
    # When the QR is taken off the screen. Money that comes later still counts.
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    paid_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class PaymentTransaction(Base):
    """A transfer SePay reported. Its id makes a repeated report add nothing."""

    __tablename__ = "payment_transactions"
    __table_args__ = (
        CheckConstraint(
            "outcome IN ('credited', 'no_order', 'wrong_amount', 'paid_before', 'settled')",
            name="ck_payment_transactions_outcome",
        ),
    )

    # SePay's own id of the transaction.
    id: Mapped[int] = mapped_column(
        BigInteger().with_variant(Integer, "sqlite"), primary_key=True, autoincrement=False
    )
    amount: Mapped[int] = mapped_column(BigInteger, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    reference: Mapped[str | None] = mapped_column(String(200))
    order_id: Mapped[UUID | None] = mapped_column(Uuid(as_uuid=True))
    # Every outcome but `credited` and `settled` waits for an admin.
    outcome: Mapped[str] = mapped_column(String(16), nullable=False)
    received_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=_now
    )
