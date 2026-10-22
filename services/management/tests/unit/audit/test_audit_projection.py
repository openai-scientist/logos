from management.audit.projection import MASK, sanitize_details

# Detail keys written by record_audit call sites today. A new key must be added here,
# with a decision on whether the admin audit log may show it.
KNOWN_SAFE_KEYS = {
    "user_id",
    "role",
    "name",
    "fields",
    "before",
    "after",
    "status",
    "method",
    "service_id",
    "code",
    "run_id",
    "sequence",
    "author_user_id",
    "provider",
    "model",
    "events",
    "url_sha256",
    "kind",
    "versions",
    "last",
    "aggregate",
    "keys",
    "gate_id",
    "option_id",
    "from",
    "to",
    "filename",
    "sha256",
    "error_code",
    "display_name",
    "content_type",
    "size_bytes",
    "reason",
    "token_budget",
    "previous_token_budget",
    "tokens_used",
    "token_limit",
    "trace_id",
    "email_verified",
}


def test_known_detail_keys_survive() -> None:
    details = {key: "value" for key in KNOWN_SAFE_KEYS}
    assert sanitize_details(details) == details


def test_secret_like_keys_are_dropped_by_exact_segment() -> None:
    details = {
        "password": "x",
        "api_key": "x",
        "access-token": "x",
        "Authorization": "x",
        "user_email": "x",
        "prompt": "x",
        "db_dsn": "x",
        "csrf": "x",
        "accessToken": "x",
        "clientSecret": "x",
        "monkey": "kept",
        "tokenizer": "kept",
    }
    assert sanitize_details(details) == {"monkey": "kept", "tokenizer": "kept"}


def test_nested_values_are_sanitized_and_capped() -> None:
    details = {
        "outer": {"secret": "x", "list": [{"otp": "1"}, "bearer abc", "sk-live", "eyJhbGci"]},
        "long": "a" * 500,
        "deep": {"a": {"b": {"c": {"d": {"e": 1}}}}},
    }
    cleaned = sanitize_details(details)
    assert cleaned["outer"] == {"list": [{}, MASK, MASK, MASK]}
    assert cleaned["long"] == "a" * 200
    assert cleaned["deep"] == {"a": {"b": {"c": MASK}}}


def test_missing_details_become_empty() -> None:
    assert sanitize_details(None) == {}
