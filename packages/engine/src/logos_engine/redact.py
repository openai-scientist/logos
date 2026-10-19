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


def _scrub_arg(value):
    """One log argument scrubbed; a value that holds no secret keeps its type (uvicorn formats
    ``status_code`` with %d)."""
    text = str(value)
    clean = scrub(text)
    return clean if clean != text else value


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
            # Keep the shape of args: uvicorn's access formatter unpacks them, and args=None
            # raised "cannot unpack non-iterable NoneType" on every access line.
            record.msg = scrub(str(record.msg))
            if isinstance(record.args, tuple):
                record.args = tuple(_scrub_arg(a) for a in record.args)
            elif isinstance(record.args, dict):
                record.args = {k: _scrub_arg(v) for k, v in record.args.items()}
        return record

    logging.setLogRecordFactory(factory)
