"""Keep secret values out of logs and failure messages."""

from __future__ import annotations

import logging
import threading
import traceback

_lock = threading.Lock()
_secrets: set[str] = set()
_longest_first: tuple[str, ...] = ()  # _secrets, longest first, so a key inside a key goes too
_installed = False


class UnsafeSecret(ValueError):
    """A secret that cannot be masked: blank, it would match between every two characters."""


def register(value: str, name: str = "secret") -> None:
    """Mask ``value`` in every log from now on, whatever its length. A blank value cannot be
    masked, so it is refused by ``name`` (the setting that holds it); the value is never shown."""
    global _longest_first
    if not value.strip():
        raise UnsafeSecret(f"{name} is blank: it cannot be masked; set a real value")
    with _lock:
        if value not in _secrets:
            _secrets.add(value)
            _longest_first = tuple(sorted(_secrets, key=len, reverse=True))


def scrub(text: str) -> str:
    for value in _longest_first:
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
            # Keep the shape of args: uvicorn's access formatter unpacks them, so args stays a
            # tuple, a dict or None.
            record.msg = scrub(str(record.msg))
            if isinstance(record.args, tuple):
                record.args = tuple(_scrub_arg(a) for a in record.args)
            elif isinstance(record.args, dict):
                record.args = {k: _scrub_arg(v) for k, v in record.args.items()}
            if record.exc_info and record.exc_info[0] is not None:
                # a formatter prints the cached text, so the traceback is scrubbed as well
                record.exc_text = scrub("".join(traceback.format_exception(*record.exc_info)))
        return record

    logging.setLogRecordFactory(factory)
