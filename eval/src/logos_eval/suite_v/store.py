"""A workspace that holds the objects of one attack and nothing else.

A stage gate reads a ``Workspace``. A run builds it from the journal of the engine; an attack builds
it from the objects the gate reads. The host only keeps what the workspace writes: it holds no
logic of any gate.
"""

from __future__ import annotations

from typing import Any

from logos_engine.harness import Actor, Workspace


class _Host:
    def __init__(self, engine_key: str):
        self.engine_key = engine_key
        self.files: dict[str, Any] = {}

    def write(self, name: str, value: Any) -> None:
        self.files[name] = value


def workspace(engine_key: str, **objects: Any) -> Workspace:
    """A workspace of ``engine_key`` with each object stored as the code of a stage stores it."""
    ws = Workspace(_Host(engine_key))
    for name, value in objects.items():
        ws.put(name, value, Actor.code)
    return ws
