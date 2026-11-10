"""Operator alerts: one JSON post to `ALERT_WEBHOOK_URL` when the Platform needs a person.

The post is tied to the commit that records the event, so a rolled-back event sends nothing and a
recorded one sends once. It runs in its own short task with a timeout: a slow or failing webhook
never delays the sweep or a request, and a failure is logged without the URL (it holds a token).
The body holds the event kind, the project and stage ids, the time and one plain sentence: no
artifact content, no project name, no key.
"""

import asyncio
import logging
from datetime import UTC, datetime

import httpx
from sqlalchemy import event

logger = logging.getLogger("management.alerts")

WEBHOOK_TIMEOUT_SECONDS = 5.0


class _HideAlertRequests(logging.Filter):
    """httpx logs each request with its URL at info level, and this URL holds a token."""

    def __init__(self) -> None:
        super().__init__()
        self.urls: set[str] = set()

    def filter(self, record: logging.LogRecord) -> bool:
        args = record.args
        if not isinstance(args, tuple) or len(args) < 2:
            return True
        return str(args[1]).split("?", 1)[0] not in self.urls


_hidden_requests = _HideAlertRequests()
logging.getLogger("httpx").addFilter(_hidden_requests)


class AlertWebhook:
    def __init__(
        self, url: str | None, *, transport: httpx.AsyncBaseTransport | None = None
    ) -> None:
        self._url = url
        self._transport = transport
        self._pending: set[asyncio.Task[None]] = set()
        if url:
            _hidden_requests.urls.add(str(httpx.URL(url)).split("?", 1)[0])

    @property
    def enabled(self) -> bool:
        return bool(self._url)

    def send_after_commit(
        self,
        db,
        kind: str,
        message: str,
        *,
        project_id=None,
        stage_id=None,
    ) -> None:
        """Post once when the transaction of `db` commits. Nothing is sent without a URL."""
        if not self._url:
            return
        body = {
            "kind": kind,
            "project_id": str(project_id) if project_id else None,
            "stage_id": str(stage_id) if stage_id else None,
            "time": datetime.now(UTC).isoformat(),
            "message": message,
        }
        event.listen(db.sync_session, "after_commit", lambda _session: self._spawn(body), once=True)

    def _spawn(self, body: dict) -> None:
        task = asyncio.get_running_loop().create_task(self._post(body))
        self._pending.add(task)
        task.add_done_callback(self._pending.discard)

    async def _post(self, body: dict) -> None:
        try:
            async with (
                asyncio.timeout(WEBHOOK_TIMEOUT_SECONDS),
                httpx.AsyncClient(
                    timeout=WEBHOOK_TIMEOUT_SECONDS, transport=self._transport
                ) as client,
            ):
                response = await client.post(self._url, json=body)
            if response.status_code >= 400:
                logger.error("alert webhook answered %s for %s", response.status_code, body["kind"])
        except Exception as exc:  # noqa: BLE001 - an alert must never break the caller
            logger.error("alert webhook was not sent for %s: %s", body["kind"], type(exc).__name__)

    async def drain(self) -> None:
        """Wait for the posts in flight (shutdown and tests)."""
        if self._pending:
            await asyncio.gather(*self._pending, return_exceptions=True)
