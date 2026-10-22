"""Content events: what an engine found, sent while it runs so the researcher sees it arrive.

A content event is an activity event ``<engine_key>.<kind>`` whose payload is a
:class:`ContentPayload`. Each engine registers its kinds once (``register``); the runtime sends
them with ``RunContext.content`` and a consumer reads them by kind.

Two fields make the stream replayable and idempotent:

* ``key`` names the item within its scope (``card:card-W1``). The same key sent again replaces
  the earlier item; the runtime only sends it again when the payload changed.
* ``scope`` is the unit of work the item belongs to (``stage-06``). ``<engine_key>.content.reset``
  with that scope means the work is being redone: its earlier items no longer hold.

Payload models allow extra fields, so an engine may add fields without a contract change.
"""

from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, Field

__all__ = [
    "CONTENT_RESET",
    "ContentModel",
    "ContentPayload",
    "ContentReset",
    "content_kinds",
    "content_model",
    "register",
    "validate_content",
]

#: Kind of the event that withdraws the items of one scope.
CONTENT_RESET = "content.reset"


class ContentModel(BaseModel):
    """A part of a content payload."""

    model_config = ConfigDict(extra="allow", populate_by_name=True)


class ContentPayload(ContentModel):
    """The payload of one content event. Subclasses set ``KIND`` and an ``EXAMPLE``."""

    KIND: ClassVar[str] = ""
    EXAMPLE: ClassVar[dict[str, Any]] = {}

    key: str = Field(min_length=1)
    scope: str = Field(min_length=1)


class ContentReset(ContentPayload):
    """The items of ``scope`` are withdrawn; the work is being redone."""

    KIND: ClassVar[str] = CONTENT_RESET
    EXAMPLE: ClassVar[dict[str, Any]] = {"key": "reset", "scope": "stage-06"}


_REGISTRY: dict[str, dict[str, type[ContentPayload]]] = {}


def register(engine_key: str, models: list[type[ContentPayload]]) -> None:
    """Declare the content kinds of ``engine_key``. Every engine also gets ``content.reset``."""
    kinds = {CONTENT_RESET: ContentReset}
    for model in models:
        if not model.KIND or model.KIND in kinds:
            raise ValueError(f"content kind {model.KIND!r} is empty or declared twice")
        kinds[model.KIND] = model
    _REGISTRY[engine_key] = kinds


def content_kinds(engine_key: str) -> dict[str, type[ContentPayload]]:
    """The content kinds ``engine_key`` registered, by kind."""
    return dict(_REGISTRY.get(engine_key, {}))


def content_model(event_type: str) -> type[ContentPayload] | None:
    """The payload model of an activity type, or None when it is not a content event."""
    engine_key, _, kind = event_type.partition(".")
    return _REGISTRY.get(engine_key, {}).get(kind)


def validate_content(event_type: str, payload: dict[str, Any]) -> ContentPayload | None:
    """Check ``payload`` against its kind; None when ``event_type`` is not a content event."""
    model = content_model(event_type)
    return None if model is None else model.model_validate(payload)


from . import hypothesis as hypothesis  # noqa: E402 - registers the hypothesis kinds
