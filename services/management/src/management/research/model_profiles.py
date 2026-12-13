from logos_contract import ModelConfig, Models
from pydantic import SecretStr
from sqlalchemy import select

from management.core.errors import APIError
from management.infra.secret_box import SecretBox, SecretBoxError
from management.research.models import CredentialVersion, IntegrationSecret, ModelProfile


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
            reason="M09.CREDENTIAL_REVOKED",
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


async def _profiles(db) -> dict[str, ModelProfile]:
    return {
        row.role: row
        for row in await db.scalars(select(ModelProfile).where(ModelProfile.scope == "global"))
    }


async def load_models(db, box) -> Models:
    profiles = await _profiles(db)
    if not {"stage", "review"} <= set(profiles):
        raise APIError(409, "MODELS_NOT_CONFIGURED", "Configure both stage and review models")
    return Models(
        **{
            role: _config(profiles[role], box, await credential(db, role))
            for role in ("stage", "review")
        }
    )


async def load_integrations(db, box) -> dict[str, SecretStr]:
    return {
        row.name: SecretStr(
            _open(
                box,
                row.value_encrypted,
                "INTEGRATION_SECRET_UNREADABLE",
                f"The saved secret for the {row.name} integration can't be read. "
                "An admin needs to enter it again.",
            )["value"]
        )
        for row in await db.scalars(
            select(IntegrationSecret).where(IntegrationSecret.name != PAPERS_ONLY_SECRET)
        )
    }


#: Kept with the integration secrets but given only to the Papers service (papers.client).
PAPERS_ONLY_SECRET = "papers_gemini_api_key"


async def role_config(db, box, role: str) -> ModelConfig:
    """The role's model with its provider key now; 409 when it has no profile or the key is gone."""
    row = (await _profiles(db)).get(role)
    if row is None:
        raise APIError(409, "MODELS_NOT_CONFIGURED", f"No {role} model is configured")
    return _config(row, box, await credential(db, role))
