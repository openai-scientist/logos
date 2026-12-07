import pytest

from logos_agent import redact


def test_a_four_character_key_is_masked():
    redact.register("k3y9", "LOGOS_TEST_KEY")
    assert redact.scrub("sent k3y9 to the endpoint") == "sent *** to the endpoint"


def test_a_blank_key_is_refused_by_name_without_its_value():
    with pytest.raises(redact.UnsafeSecret) as refused:
        redact.register("  ", "LOGOS_TEST_KEY")
    assert "LOGOS_TEST_KEY" in str(refused.value)
