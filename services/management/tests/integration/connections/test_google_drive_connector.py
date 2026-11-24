from management.connections.connectors.google_drive import quoted


def test_a_quote_or_a_backslash_cannot_end_a_string_of_a_search() -> None:
    assert quoted("plain.csv") == "'plain.csv'"
    assert quoted("it's") == r"'it\'s'"
    assert quoted("a\\b") == r"'a\\b'"
    # The backslash first: the one that escapes a quote is not escaped again.
    assert quoted("\\'") == r"'\\\''"
