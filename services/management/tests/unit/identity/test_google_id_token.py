"""Who signs in with Google is what its ID token says, so a token made for another client, by
another issuer or already expired signs nobody in."""

import base64
import json
import time

import httpx
import pytest

from management.identity.google_oauth import GoogleOAuth, GoogleOAuthError

CLIENT = "this-client.apps.googleusercontent.com"
GOOD = {"aud": CLIENT, "iss": "https://accounts.google.com", "sub": "1", "email": "a@example.com"}


async def _sign_in(**claims):
    body = {**GOOD, "exp": time.time() + 600, **claims}
    payload = base64.urlsafe_b64encode(json.dumps(body).encode()).decode().rstrip("=")
    google = GoogleOAuth(
        CLIENT,
        "secret",
        "http://localhost/callback",
        transport=httpx.MockTransport(
            lambda _: httpx.Response(200, json={"id_token": f"head.{payload}.signature"})
        ),
    )
    return await google.exchange("code")


@pytest.mark.asyncio
async def test_a_token_google_issued_to_this_client_signs_its_subject_in():
    who = await _sign_in(email_verified=True)
    assert (who.subject, who.email, who.email_verified) == ("1", "a@example.com", True)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "claims",
    [
        {"aud": "another-client.apps.googleusercontent.com"},
        {"iss": "https://accounts.example.com"},
        {"exp": time.time() - 1},
        {"exp": None},
        {"sub": ""},
    ],
    ids=["audience", "issuer", "expired", "no expiry", "no subject"],
)
async def test_any_other_token_signs_nobody_in(claims):
    with pytest.raises(GoogleOAuthError):
        await _sign_in(**claims)
