import base64
import json
from datetime import UTC, datetime
from uuid import uuid4

import pytest

from management.audit import cursor
from management.core.errors import APIError

FILTERS = {"project_id": None, "action": "run.created"}
FIXED_ID = "6f1c1d1e-0000-4000-8000-000000000001"


def _raw(payload: dict) -> str:
    return base64.urlsafe_b64encode(json.dumps(payload).encode()).decode().rstrip("=")


def test_roundtrip_keeps_time_and_id() -> None:
    event_id = uuid4()
    at = datetime(2026, 10, 22, 9, 30, 1, 123456, tzinfo=UTC)
    assert cursor.decode(cursor.encode(at, event_id, FILTERS), FILTERS) == (at, event_id)


def test_naive_stored_time_is_treated_as_utc() -> None:
    event_id = uuid4()
    raw = cursor.encode(datetime(2026, 10, 22, 9, 30), event_id, FILTERS)
    assert cursor.decode(raw, FILTERS)[0] == datetime(2026, 10, 22, 9, 30, tzinfo=UTC)


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "not base64 !!",
        _raw({"t": "2026-10-22T09:30:00+00:00", "i": "nope", "f": "x"}),
        _raw({"t": "2026-10-22T09:30:00", "i": FIXED_ID, "f": cursor.filter_hash(FILTERS)}),
        _raw({"t": "2026-10-22T09:30:00+00:00", "i": FIXED_ID}),
        "a" * 257,
    ],
    ids=["empty", "bad-base64", "bad-uuid", "naive-time", "no-filter-hash", "too-long"],
)
def test_malformed_cursor_is_rejected(raw: str) -> None:
    with pytest.raises(APIError) as error:
        cursor.decode(raw, FILTERS)
    assert error.value.code == "INVALID_AUDIT_CURSOR"
    assert error.value.status_code == 422


def test_cursor_from_other_filters_is_rejected() -> None:
    raw = cursor.encode(datetime.now(UTC), uuid4(), FILTERS)
    with pytest.raises(APIError) as error:
        cursor.decode(raw, {**FILTERS, "action": "run.deleted"})
    assert error.value.code == "INVALID_AUDIT_CURSOR"
