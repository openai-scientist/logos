from management.audit.projection import MASK, sanitize_details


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
