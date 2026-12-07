"""KernelClient: how management and the tests reach ``KernelHost`` (``POST /<op>``).

Each method answers the host's reply as a dict, whose ``status`` is ``ok``, ``withheld``,
``failed``, ``timeout`` or ``sandbox_unavailable`` (``replay`` answers ``ok`` or ``diverged``).
A host that cannot be reached, or that refuses the request, is ``sandbox_unavailable``."""

from __future__ import annotations

import base64
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

import httpx

from .host import QUEUE_SECONDS, SERVICE_KEY_HEADER

#: Time the transport allows past a command's own limit, for the queue and a restore.
_GRACE_SECONDS = QUEUE_SECONDS + 120.0


@dataclass(frozen=True)
class KernelClient:
    url: str
    key: str = field(repr=False)
    seconds: float = 60.0
    transport: httpx.BaseTransport | None = field(default=None, repr=False, compare=False)

    def load(self, study: str, workspace: str, name: str, parquet: bytes) -> dict:
        body = {"study": study, "workspace": workspace, "name": name}
        body["parquet"] = base64.b64encode(parquet).decode("ascii")
        return self._post("load", body)

    def exec(
        self,
        study: str,
        workspace: str,
        code: str,
        *,
        allowed: Iterable[str] = (),
        seconds: float | None = None,
    ) -> dict:
        body = {"study": study, "workspace": workspace, "code": code, "allowed": sorted(allowed)}
        return self._post("exec", body, seconds)

    def step(
        self,
        study: str,
        workspace: str,
        name: str,
        code: str,
        *,
        allowed: Iterable[str] = (),
        seconds: float | None = None,
    ) -> dict:
        body = {"study": study, "workspace": workspace, "name": name, "code": code}
        body["allowed"] = sorted(allowed)
        return self._post("step", body, seconds)

    def digest(self, study: str, workspace: str, name: str) -> dict:
        return self._post("digest", {"study": study, "workspace": workspace, "name": name})

    def reset(self, study: str, workspace: str) -> dict:
        return self._post("reset", {"study": study, "workspace": workspace})

    def log(self, study: str) -> list[dict]:
        """The study's log (loads, resets and runs); empty when the host cannot be reached."""
        return list(self._post("log", {"study": study}).get("entries") or [])

    def replay(self, study: str, entries: Iterable[Mapping[str, Any]]) -> dict:
        body = {"study": study, "entries": [dict(e) for e in entries]}
        return self._post("replay", body, 3600.0)

    def _post(self, op: str, body: dict, seconds: float | None = None) -> dict:
        if seconds is not None:
            body["seconds"] = seconds
        limit = (seconds or self.seconds) + _GRACE_SECONDS
        try:
            with httpx.Client(transport=self.transport, timeout=limit) as client:
                target = self.url.rstrip("/") + "/" + op
                response = client.post(target, json=body, headers={SERVICE_KEY_HEADER: self.key})
        except httpx.HTTPError:
            return {"status": "sandbox_unavailable", "detail": "the kernel host was not reached"}
        if response.status_code != 200:
            detail = f"the kernel host answered {response.status_code}"
            return {"status": "sandbox_unavailable", "detail": detail}
        try:
            reply = response.json()
        except ValueError:
            return {"status": "sandbox_unavailable", "detail": "the kernel host sent no reply"}
        return reply if isinstance(reply, dict) else {"status": "sandbox_unavailable"}
