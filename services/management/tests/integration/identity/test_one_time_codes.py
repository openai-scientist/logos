from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import select

from management.identity.models import EmailOtp, User
from management.identity.one_time_codes import OtpPurpose, check_code, issue_code
from tests.helpers.harness import Harness

START = datetime(2026, 10, 5, 9, 0, tzinfo=UTC)
VERIFY = OtpPurpose.SIGN_IN


async def new_user(harness: Harness, email: str = "owner@example.com") -> User:
    async with harness.factory() as db:
        user = User(email=email, email_normalized=email)
        db.add(user)
        await db.commit()
    return user


async def issue(harness: Harness, user: User, at: datetime, purpose=VERIFY) -> str | None:
    """Each call uses its own session, so every row is read back as the database returns it."""
    async with harness.factory() as db:
        code = await issue_code(db, harness.settings, user, purpose, now=at)
        await db.commit()
    return code


async def check(harness: Harness, user: User, code: str, at: datetime, purpose=VERIFY) -> bool:
    async with harness.factory() as db:
        result = await check_code(db, harness.settings, user, purpose, code, now=at)
        await db.commit()
    return result


async def stored(harness: Harness, user: User, purpose=VERIFY) -> EmailOtp:
    async with harness.factory() as db:
        return await db.scalar(
            select(EmailOtp).where(EmailOtp.user_id == user.id, EmailOtp.purpose == purpose)
        )


def wrong(code: str) -> str:
    return f"{(int(code) + 1) % 10**6:06d}"


def minutes(count: float) -> datetime:
    return START + timedelta(minutes=count)


@pytest.fixture(autouse=True)
def production_limits(harness: Harness) -> None:
    # The harness lifts these so tests can sign in repeatedly; here they are the subject.
    harness.settings.otp_resend_cooldown_seconds = 60
    harness.settings.otp_max_sends_per_hour = 5


@pytest.mark.asyncio
async def test_a_code_expires_and_is_spent_after_five_checks(harness: Harness) -> None:
    user = await new_user(harness)
    code = await issue(harness, user, START)
    assert await check(harness, user, code, minutes(10)) is False
    assert await check(harness, user, code, minutes(9.9)) is True

    code = await issue(harness, user, minutes(20))
    for _ in range(5):
        assert await check(harness, user, wrong(code), minutes(21)) is False
    # The sixth check fails even with the right code.
    assert await check(harness, user, code, minutes(21)) is False
    assert (await stored(harness, user)).failed_attempts == 5


@pytest.mark.asyncio
async def test_ten_wrong_checks_lock_the_purpose_for_an_hour(harness: Harness) -> None:
    user = await new_user(harness)
    code = await issue(harness, user, START)
    for _ in range(5):
        assert await check(harness, user, wrong(code), START) is False
    code = await issue(harness, user, minutes(2))
    for _ in range(4):
        assert await check(harness, user, wrong(code), minutes(2)) is False
    assert (await stored(harness, user)).locked_until is None
    assert await check(harness, user, wrong(code), minutes(2)) is False

    row = await stored(harness, user)
    assert row.code_digest is None and row.failed_attempts == 0
    # While locked: the right code fails and no new code is issued.
    assert await check(harness, user, code, minutes(3)) is False
    assert await issue(harness, user, minutes(30)) is None
    assert await issue(harness, user, minutes(61.9)) is None

    code = await issue(harness, user, minutes(62))
    assert code is not None
    assert await check(harness, user, code, minutes(62)) is True
