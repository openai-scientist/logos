"""What the data core computes from content that never changes, kept once per hash.

A table read from its raw bytes, the hash of its rows, the check that layer 1 gives back the
file, and the checks of the suite that read no outcome are functions of content named by a hash
(the raw file's, the data version's, the checks' version and the ``Params``). ``FACTS`` keeps them
for the whole process, keyed by that hash, so a second call with the same content does not
compute them again; the platform keeps its tables of dataset versions here too
(``management.workspace.data.tables``). A fact is never a second source of truth: drop it and
it is computed again, the same.

The least recently used fact leaves first once ``limit`` facts are held, or once the tables among
them take more than ``max_bytes``: a few large tables must not fill the memory of the process."""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Callable, Hashable
from typing import Any, TypeVar

import pandas as pd

Computed = TypeVar("T")

#: How many facts the process holds: a few tables of a few Workspaces, with their checks.
LIMIT = 64
#: How many bytes of tables it holds; the fact last used stays however large it is.
MAX_BYTES = 256 * 1024 * 1024


def weight(value: Any) -> int:
    """The bytes a table takes: a stored file, a frame, or a table read with its cells as written.
    Anything else is small and weighs nothing."""
    if isinstance(value, bytes):
        return len(value)
    if isinstance(value, pd.DataFrame):
        return int(value.memory_usage(deep=True).sum())
    if isinstance(frame := getattr(value, "frame", None), pd.DataFrame):
        return weight(frame) + getattr(getattr(value, "texts", None), "nbytes", 0)
    return 0


class Facts:
    def __init__(self, limit: int = LIMIT, max_bytes: int = MAX_BYTES) -> None:
        self.limit = limit
        self.max_bytes = max_bytes
        self._weights: dict[tuple[str, Hashable], int] = {}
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
        taken = weight(value)
        with self._lock:
            # one table kept under two names is held once
            if any(v is value for k, v in self.entries.items() if k != (kind, key)):
                taken = 0
            self.entries[(kind, key)] = value
            self._weights[(kind, key)] = taken
            self.entries.move_to_end((kind, key))
            while len(self.entries) > self.limit or (
                len(self.entries) > 1 and sum(self._weights.values()) > self.max_bytes
            ):
                gone, _ = self.entries.popitem(last=False)
                del self._weights[gone]

    def of(self, kind: str, key: Hashable, compute: Callable[[], Computed]) -> Computed:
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
            self._weights.clear()
            self.computed.clear()


FACTS = Facts()
