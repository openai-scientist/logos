"""The route of a request is searched once for each shape of path.

FastAPI keeps an included router as a router of its own and tries the routes of each in turn, so a
request to the last of our few hundred routes ran some six hundred pattern matches, more work than
its answer. Two paths that differ only in their ids are answered by the same route: the one found
first is tried first the next time, and matched as before. When it does not match, every route is
tried in turn, as FastAPI does.
"""

from __future__ import annotations

import copy
import re
from typing import Any

from fastapi import routing
from starlette._utils import get_route_path
from starlette.routing import Match

#: How many shapes one router remembers; a path with free text in it has a shape of its own.
KEPT = 2048

_ID = re.compile(r"(?<=/)(?:([0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12})|\d+)(?=/|$)")


def shape_of(path: str) -> str:
    """The path with each id replaced by its kind: a UUID or a whole number."""
    return _ID.sub(lambda found: ":uuid" if found[1] else ":number", path)


def install() -> None:
    """Remember routes in every included router of this process. Does nothing with a FastAPI that
    keeps included routes another way."""
    router = getattr(routing, "_IncludedRouter", None)
    if router is None or not hasattr(router, "_match") or hasattr(router, "_match_all"):
        return
    router._match_all = match_all = router._match

    def match(self: Any, scope: Any) -> Any:
        if scope["type"] != "http":
            return match_all(self, scope)
        known = self.__dict__.setdefault("_known_shapes", {})
        key = (scope["method"], shape_of(get_route_path(scope)))
        if (one := known.get(key)) is not None:
            found = match_all(one, scope)
            if found[0] == Match.FULL:
                return found
        found = match_all(self, scope)
        _, _, route, context = found
        if found[0] == Match.FULL:
            winner = context if context is not None else route
            one = copy.copy(self)
            one.effective_candidates = lambda: (winner,)
            if len(known) >= KEPT:
                known.clear()
            known[key] = one
        return found

    router._match = match
