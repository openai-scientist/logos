"""What the data core computes from content that never changes, kept once per hash.

A table read from its raw bytes, the hash of its rows, the check that layer 1 gives back the
file, and the checks of the suite that read no outcome are functions of content named by a hash
(the raw file's, the data version's, the checks' version and the ``Params``). ``FACTS`` keeps them
for the whole process, keyed by that hash, so a second call with the same content does not
compute them again; the platform keeps its tables of dataset versions here too
(``management.workspace.data.tables``). A fact is never a second source of truth: drop it and
it is computed again, the same.

The least recently used fact leaves first once ``limit`` facts are held."""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Callable, Hashable
from typing import Any, TypeVar

T = TypeVar("T")

#: How many facts the process holds: a few tables of a few Workspaces, with their checks.
LIMIT = 64


class Facts:
    def __init__(self, limit: int = LIMIT) -> None:
        self.limit = limit
        self.entries: OrderedDict[tuple[str, Hashable], Any] = OrderedDict()
        self.computed: dict[str, int] = {}  # how many times each kind was computed (tests)
        self._lock = threading.RLock()

    def get(self, kind: str, key: Hashable) -> Any | None:
        with self._lock:
            found = self.entries.get((kind, key))
            if found is not None:
                self.entries.move_to_end((kind, key))
            return found

    def put(self, kind: str, key: Hashable, value: Any) -> None:
        with self._lock:
            self.entries[(kind, key)] = value
            self.entries.move_to_end((kind, key))
            while len(self.entries) > self.limit:
                self.entries.popitem(last=False)

    def of(self, kind: str, key: Hashable, compute: Callable[[], T]) -> T:
        """The fact ``kind`` of ``key``, computed once."""
        found = self.get(kind, key)
        if found is not None:
            return found
        made = compute()
        with self._lock:
            self.computed[kind] = self.computed.get(kind, 0) + 1
        self.put(kind, key, made)
        return made

    def clear(self) -> None:
        with self._lock:
            self.entries.clear()
            self.computed.clear()


FACTS = Facts()
