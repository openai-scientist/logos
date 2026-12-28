"""Production does not start on a setting that is only safe on a developer's machine."""

import pytest
from pydantic import ValidationError

from management.core.config import Settings
from tests.helpers.harness import CONNECTION_KEY

SAFE = {
    "app_env": "production",
    "cookie_secure": True,
    "session_signing_secret": "a-real-session-signing-secret-of-40-chars",
    "cors_allowed_origins": "https://app.example.com",
    "resend_api_key": "key",
    "app_url": "https://app.example.com",
    "connection_secret_key": CONNECTION_KEY,
    "storage_backend": "local",
    "allow_local_storage": True,
    "connection_allow_private_hosts": False,
    "logos_bench_mode": False,
    "default_admin_email": None,
}


def test_production_starts_on_safe_settings():
    assert Settings(_env_file=None, **SAFE).app_env == "production"


@pytest.mark.parametrize(
    ("unsafe", "said"),
    [
        ({"cookie_secure": False}, "secure session cookies"),
        ({"session_signing_secret": "local-only-" + "x" * 40}, "session signing secret"),
        ({"cors_allowed_origins": "http://app.example.com"}, "CORS origins must use HTTPS"),
        ({"app_url": "http://app.example.com"}, "app_url must use HTTPS"),
        ({"connection_secret_key": None}, "connection_secret_key is required"),
        ({"allow_local_storage": False}, "storage_backend=r2, or allow_local_storage"),
        ({"connection_allow_private_hosts": True}, "connection_allow_private_hosts"),
        ({"logos_bench_mode": True}, "logos_bench_mode"),
        ({"default_admin_email": "admin@example.com"}, "default admin"),
    ],
    ids=lambda x: next(iter(x)) if isinstance(x, dict) else "",
)
def test_production_refuses_an_unsafe_setting(unsafe, said):
    with pytest.raises(ValidationError, match=said):
        Settings(_env_file=None, **{**SAFE, **unsafe})
