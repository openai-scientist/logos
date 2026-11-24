import pytest
from cryptography.fernet import Fernet

from management.infra.secret_box import SecretBox, SecretBoxError
from tests.helpers.harness import CONNECTION_KEY


def test_a_sealed_secret_opens_only_with_the_same_key() -> None:
    box = SecretBox(CONNECTION_KEY)
    secret = {"password": "p@ss wörd"}

    sealed = box.seal(secret)

    assert "p@ss" not in sealed
    assert box.open(sealed) == secret
    # Each seal uses a fresh IV, so equal secrets do not produce equal rows.
    assert box.seal(secret) != sealed
    other = SecretBox(Fernet.generate_key().decode())
    with pytest.raises(SecretBoxError):
        other.open(sealed)
    with pytest.raises(SecretBoxError):
        box.open("not-a-token")
