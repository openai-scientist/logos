"""The models of the Design Workspace's agents when the server sets no LOGOS_AGENT_* model: the
Platform's own model profiles, the ones its stages run on. The assistant takes the ``stage``
profile, the critic the ``review`` profile: two models, so the critic reads the plan independently.

The API key is opened here with the server's SecretBox and goes to the model client only; it is
never logged nor returned. A revoked or unreadable key gives no model, and the Workspace says the
agent is unavailable, as it does without any model."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from logos_agent import AgentConfig, ConfigError, Role, build_model
from sqlalchemy import select

from management.infra.secret_box import SecretBoxError
from management.research.models import CredentialVersion, ModelProfile

log = logging.getLogger(__name__)

#: Which Platform profile each agent role of the Design Workspace takes.
PROFILE_OF = {Role.ASSISTANT: "stage", Role.CRITIC: "review"}
EFFORTS = ("minimal", "low", "medium", "high")


@dataclass(frozen=True)
class PlatformModel:
    config: AgentConfig

    @property
    def name(self) -> str:
        return self.config.model

    def model(self):
        return build_model(self.config)

    def settings(self):
        return self.config.model_settings()


def env_configured() -> bool:
    """The server's own LOGOS_AGENT_* settings win when they are set."""
    try:
        AgentConfig.from_env()
    except ConfigError:
        return False
    return True


async def platform_model(app_state, role: Role) -> PlatformModel | None:
    """The Platform profile of ``role`` with its key, or None when there is none to use."""
    profile = PROFILE_OF.get(role)
    box = getattr(app_state, "secret_box", None)
    factory = getattr(app_state, "session_factory", None)
    if profile is None or box is None or factory is None:
        return None
    async with factory() as db:
        row = await db.scalar(
            select(ModelProfile).where(ModelProfile.role == profile, ModelProfile.scope == "global")
        )
        key = await db.scalar(
            select(CredentialVersion)
            .where(CredentialVersion.role == profile)
            .order_by(CredentialVersion.version.desc())
            .limit(1)
        )
    if (
        row is None
        or not row.base_url
        or key is None
        or key.state == "revoked"
        or not key.ciphertext
    ):
        return None
    try:
        api_key = box.open(key.ciphertext)["api_key"]
    except (SecretBoxError, KeyError, TypeError):
        log.warning("design agent: the %s model's key cannot be opened", profile)
        return None
    effort = (row.extra or {}).get("reasoning_effort")
    return PlatformModel(
        AgentConfig(
            base_url=row.base_url,
            model=row.model,
            api_key=api_key,
            reasoning_effort=effort if effort in EFFORTS else None,
        )
    )


async def runtime_model(app_state, role: Role):
    """Use the platform model profile when the server has no workspace model override."""
    if getattr(app_state, "workspace_models", None) is not None or env_configured():
        return None, None
    found = await platform_model(app_state, role)
    return (None, None) if found is None else (found.model(), found.settings())
