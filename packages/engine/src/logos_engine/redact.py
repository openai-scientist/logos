"""Keep secret values out of logs and failure messages."""

from __future__ import annotations

import logging
import threading

_lock = threading.Lock()
_secrets: set[str] = set()
_installed = False
MIN_LENGTH = 6  # shorter values would blank ordinary words


def register(value: str) -> None:
    if len(value) >= MIN_LENGTH:
        with _lock:
            _secrets.add(value)


def scrub(text: str) -> str:
    with _lock:
        values = sorted(_secrets, key=len, reverse=True)
    for value in values:
        text = text.replace(value, "***")
    return text


def install_log_scrubbing() -> None:
    """Scrub every log record's message, whatever logger made it. Idempotent."""
    global _installed
    if _installed:
        return
    _installed = True
    previous = logging.getLogRecordFactory()

    def factory(*args, **kwargs):
        record = previous(*args, **kwargs)
        if _secrets:
            record.msg = scrub(record.getMessage())
            record.args = None
        return record

    logging.setLogRecordFactory(factory)
