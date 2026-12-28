from management.audit.projection import sanitize_details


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
