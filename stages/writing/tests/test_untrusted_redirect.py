"""A reference lookup must never follow a redirect to an address inside the network."""

import contextlib
from functools import partial
from types import SimpleNamespace

import httpx
import pytest

from logos_writing.steps import intake


def _context() -> SimpleNamespace:
    return SimpleNamespace(settings=SimpleNamespace(contact_email="", lookup_timeout=5.0))


def _client_that_answers(monkeypatch, handler) -> list[str]:
    """Route the engine's lookup client through ``handler``; return the hosts it is asked for."""
    hosts: list[str] = []

    def answer(request: httpx.Request) -> httpx.Response:
        hosts.append(request.url.host)
        return handler(request)

    monkeypatch.setattr(
        intake.httpx, "Client", partial(httpx.Client, transport=httpx.MockTransport(answer))
    )
    return hosts


def _redirecting_to(target: str):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.crossref.org":
            return httpx.Response(302, headers={"Location": target})
        return httpx.Response(200, json={"reached": request.url.host})

    return handler


@pytest.mark.parametrize(
    "target",
    [
        "http://169.254.169.254/latest/meta-data/",
        "http://127.0.0.1:8000/health",
        "http://10.0.0.5/internal",
        "http://localhost/admin",
    ],
)
def test_a_lookup_that_redirects_to_a_private_address_is_refused(monkeypatch, target):
    hosts = _client_that_answers(monkeypatch, _redirecting_to(target))
    fetch = intake.live_fetch(_context())
    with contextlib.suppress(httpx.HTTPError):  # only the hosts asked for count
        fetch("https://api.crossref.org/works/10.1/x", {})
    private = httpx.URL(target).host
    assert private not in hosts, f"the lookup followed a redirect to {private}"


def test_a_host_label_over_63_characters_is_refused_not_raised_as_a_unicode_error():
    request = httpx.Request("GET", "https://" + "a" * 64 + ".example.com/works/1")
    with pytest.raises(httpx.ConnectError, match="invalid host"):
        intake._refuse_inside_the_network(request)


def test_a_lookup_that_redirects_to_a_public_service_still_works(monkeypatch):
    """Positive control: the guard must leave an ordinary public redirect alone."""
    hosts = _client_that_answers(monkeypatch, _redirecting_to("https://doi.org/10.1/x"))
    response = intake.live_fetch(_context())("https://api.crossref.org/works/10.1/x", {})
    assert response.status_code == 200
    assert hosts == ["api.crossref.org", "doi.org"]
