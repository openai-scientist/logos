from logos_contract import ModelConfig
from sqlalchemy import select

from management.core.errors import APIError
from management.infra.secret_box import SecretBox, SecretBoxError
from management.research.models import CredentialVersion


def require_secret_box(box):
    if box is None:
        raise APIError(503, "SECRET_KEY_NOT_CONFIGURED", "Secret encryption is not configured")
    return box


def _open(box: SecretBox | None, ciphertext: str, code: str, message: str) -> dict:
    """A secret sealed under an earlier CONNECTION_SECRET_KEY fails; name the one to re-enter."""
    try:
        return require_secret_box(box).open(ciphertext)
    except SecretBoxError:
        raise APIError(409, code, message) from None


async def credential(db, role: str) -> CredentialVersion | None:
    """The newest key version of a model role, or None when no key was ever saved."""
    return await db.scalar(
        select(CredentialVersion)
        .where(CredentialVersion.role == role)
        .order_by(CredentialVersion.version.desc())
        .limit(1)
    )


def _config(row, box, version: CredentialVersion | None) -> ModelConfig:
    """Fails closed: a revoked key gives no run a key from anywhere else."""
    if version is not None and version.state == "revoked":
        raise APIError(
            409,
            "CREDENTIAL_UNAVAILABLE",
            f"The API key for the {row.role} model was revoked. An admin needs to save a new one.",
            reason="CREDENTIAL_REVOKED",
        )
    key = (
        _open(
            box,
            version.ciphertext,
            "MODEL_KEY_UNREADABLE",
            f"The saved API key for the {row.role} model can't be read. "
            "An admin needs to enter it again.",
        )["api_key"]
        if version is not None
        else None
    )
    return ModelConfig(
        provider=row.provider, base_url=row.base_url, model=row.model, api_key=key, extra=row.extra
    )
