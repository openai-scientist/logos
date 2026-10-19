"""Read-only PyPI metadata client: pins an algorithm baseline to a package and an exact version."""

import re

import httpx

from logos_experiment_design.agents.resources import http

#: A PyPI name, optionally pinned as ``name==version``.
_PACKAGE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)(?:==([A-Za-z0-9][A-Za-z0-9._!+-]*))?$")


class PyPIUnavailable(Exception):
    """PyPI could not answer: network error, 429, 5xx or malformed body."""


def parse_package(value: str | None) -> tuple[str, str | None] | None:
    """``(name, version or None)`` for a valid package spec; None for anything else."""
    match = _PACKAGE.match((value or "").strip())
    return (match[1], match[2]) if match else None


class PyPIClient:
    def __init__(
        self,
        transport: httpx.BaseTransport | None = None,
        base_url: str = "https://pypi.org",
        timeout: float = 20.0,
    ):
        self._client = httpx.Client(
            base_url=base_url,
            headers={"Accept": "application/json"},
            timeout=timeout,
            transport=transport,
            follow_redirects=True,
        )

    def __repr__(self) -> str:
        return f"PyPIClient(base_url={str(self._client.base_url)!r})"

    def close(self) -> None:
        self._client.close()

    def project(self, name: str, version: str | None = None) -> dict | None:
        """The JSON of the latest release (or of ``version``); None when PyPI does not know it."""
        path = f"/pypi/{name}/{version}/json" if version else f"/pypi/{name}/json"
        try:
            response = http.get(self._client, path)
        except httpx.HTTPError as exc:
            raise PyPIUnavailable(f"network error: {type(exc).__name__}") from exc
        if response.status_code == 404:
            return None
        if response.status_code != 200:
            raise PyPIUnavailable(f"HTTP {response.status_code}")
        try:
            body = response.json()
        except ValueError as exc:
            raise PyPIUnavailable("response is not JSON") from exc
        if not isinstance(body, dict):
            raise PyPIUnavailable("unexpected project response")
        return body
