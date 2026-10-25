from collections.abc import Callable

import httpx


class FakePublicFiles:
    """The public dataset hosts: answers each download with `respond(request)` and records it.

    Install `transport` as `app.state.public_download_transport`.
    """

    def __init__(self, respond: Callable[[httpx.Request], httpx.Response]) -> None:
        self.respond = respond
        self.requests: list[httpx.Request] = []
        self.transport = httpx.MockTransport(self._handle)

    def _handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self.respond(request)
