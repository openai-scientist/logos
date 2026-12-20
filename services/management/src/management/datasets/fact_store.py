"""The data core's checks kept beyond the process, in ``table_checks``.

``logos_dataset.facts.FACTS`` computes the checks that read no outcome once per table, checks'
version, ``Params`` and view (``suite._table_key``), but only for the life of one process. This
store keeps them in the database under the same key, so the Survey of a Data Workspace reads what
the upload's profile already computed for the same table and view, and nothing is computed again
after a restart or in another process. A fact the store cannot give back is computed, as before.

The core runs these checks in worker threads; the database is reached through the application's
event loop. Called on that loop's own thread, the store answers nothing rather than block it."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import threading
from collections.abc import Hashable
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import select

from management.datasets.models import TableCheck

logger = logging.getLogger("management.datasets.fact_store")

#: The kinds of fact kept in the database: the checks of the suite that read no outcome.
DURABLE = ("table_checks",)
#: The name a core fact is kept under, apart from the upload's own checks.
CHECK_NAME = {"table_checks": "core:table_checks"}
TIMEOUT_SECONDS = 10


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def row_key(kind: str, key: Hashable) -> dict[str, str]:
    """The ``table_checks`` key of a core fact. ``suite._table_key`` is (table hash, data version,
    checks' version, ``Params``, outcome, roles, column roles, units): the table hash and the
    checks' version are kept as they are, the ``Params`` as their hash, and what the checks read
    of the view (the data version, the outcome set aside, the roles and the units) as the role
    hash."""
    table, version_id, checker, params, *view = key  # type: ignore[misc]
    return {
        "table_sha256": str(table),
        "check": CHECK_NAME[kind],
        "checker_version": str(checker),
        "params_hash": _digest(params),
        "row_scope": "all",
        "role_hash": _digest([version_id, *view]),
    }


def _dump(kind: str, value: Any) -> dict[str, Any]:
    return {"findings": [f.model_dump(mode="json") for f in value]}


def _restore(kind: str, result: dict[str, Any] | None) -> Any | None:
    from logos_data.objects import Finding

    if not result or "findings" not in result:
        return None
    return [Finding.model_validate(f) for f in result["findings"]]


class TableCheckFacts:
    """A ``FactStore`` over ``table_checks``, reached through the application's event loop."""

    def __init__(self, loop: asyncio.AbstractEventLoop, session_factory) -> None:
        self.loop = loop
        self.session_factory = session_factory
        self._loop_thread = threading.get_ident()

    def _call(self, coroutine) -> Any:
        if threading.get_ident() == self._loop_thread or self.loop.is_closed():
            coroutine.close()
            return None
        return asyncio.run_coroutine_threadsafe(coroutine, self.loop).result(TIMEOUT_SECONDS)

    def load(self, kind: str, key: Hashable) -> Any | None:
        return self._call(self._load(kind, key))

    def save(self, kind: str, key: Hashable, value: Any) -> None:
        self._call(self._save(kind, key, value))

    async def _load(self, kind: str, key: Hashable) -> Any | None:
        where = row_key(kind, key)
        async with self.session_factory() as db:
            row = await db.scalar(
                select(TableCheck).where(
                    *(getattr(TableCheck, k) == v for k, v in where.items()),
                    TableCheck.status == "done",
                )
            )
            return _restore(kind, row.result) if row is not None else None

    async def _save(self, kind: str, key: Hashable, value: Any) -> None:
        where = row_key(kind, key)
        async with self.session_factory() as db:
            row = await db.scalar(
                select(TableCheck).where(*(getattr(TableCheck, k) == v for k, v in where.items()))
            )
            now = datetime.now(UTC)
            if row is None:
                db.add(
                    TableCheck(**where, status="done", result=_dump(kind, value), computed_at=now)
                )
            else:
                row.status, row.result, row.error_kind, row.computed_at = (
                    "done", _dump(kind, value), None, now,
                )  # fmt: skip
            try:
                await db.commit()
            except Exception:  # another process kept the same fact first: theirs stands
                await db.rollback()


def install(state) -> None:
    """Keep the core's table checks in the database for this process (on startup)."""
    from logos_dataset.facts import FACTS

    FACTS.use(TableCheckFacts(asyncio.get_running_loop(), state.session_factory), DURABLE)


def uninstall() -> None:
    from logos_dataset.facts import FACTS

    FACTS.use(None)
