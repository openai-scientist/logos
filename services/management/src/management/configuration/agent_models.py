"""The models the Workspaces' agents run on: the Platform's model profiles, the only source of an
endpoint, its key and its own model. The assistant takes the ``stage`` profile, the critic the
``review`` profile: two models, so the critic reads the work independently. Explore takes the
``explore`` profile when saved, else the ``stage`` one. A project or a Workspace chooses another
model of the same endpoint, or another effort, through the catalogue.

The LOGOS_AGENT_* environment only fills the profiles of a Platform that has none
(``seed_profiles``, at start-up); after that it is not read.

The key is opened here with the server's SecretBox and goes to the model client only; it is never
logged nor returned. A revoked or unreadable key gives no model.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import Any

from logos_agent import AgentConfig, ConfigError, Role
from logos_agent.config import APIS, DEFAULT_EFFORT, EFFORTS
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from management.infra.secret_box import SecretBoxError
from management.research.models import CredentialVersion, ModelProfile

log = logging.getLogger(__name__)

#: The profile and the settings of each agent role.
PROFILE_OF = {Role.ASSISTANT: "stage", Role.TUTOR: "stage", Role.CRITIC: "review"}
PREFIX = {"stage": "agent", "review": "critic"}


async def profile_of(db: AsyncSession, name: str) -> ModelProfile | None:
    return await db.scalar(
        select(ModelProfile).where(ModelProfile.role == name, ModelProfile.scope == "global")
    )


def offered(row: ModelProfile | None, values: Mapping[str, Any], name: str) -> list[str]:
    """The models that may be chosen for the profile ``name``: its own, then the ones the
    Platform allows beside it."""
    own = [] if row is None else [row.model]
    return list(dict.fromkeys([*own, *values[f"{PREFIX[name]}.allowed_models"]]))


async def opened(db: AsyncSession, secret_box, name: str) -> tuple[ModelProfile, str] | None:
    """The profile ``name`` with its newest key opened, or None when it has no usable one."""
    row = await profile_of(db, name)
    key = await db.scalar(
        select(CredentialVersion)
        .where(CredentialVersion.role == name)
        .order_by(CredentialVersion.version.desc())
        .limit(1)
    )
    if row is None or not row.base_url or key is None or not key.ciphertext:
        return None
    if key.state == "revoked" or secret_box is None:
        return None
    try:
        return row, str(secret_box.open(key.ciphertext)["api_key"])
    except (SecretBoxError, KeyError, TypeError):
        log.warning("the key of the %s model cannot be opened", name)
        return None


async def explore_config(db: AsyncSession, secret_box) -> AgentConfig | None:
    """The model Explore runs on: the ``explore`` profile, else the assistant's ``stage``
    profile; None when neither is usable."""
    for name in ("explore", "stage"):
        found = await opened(db, secret_box, name)
        if found is not None:
            row, api_key = found
            return AgentConfig(base_url=row.base_url, model=row.model, api_key=api_key)
    return None


async def config_of(
    db: AsyncSession,
    secret_box,
    role: Role,
    values: Mapping[str, Any],
    *,
    kept: frozenset[str] = frozenset(),
) -> AgentConfig | None:
    """The endpoint, key, model and effort ``role`` runs on under ``values`` (the resolved
    settings), or None when the Platform has no usable profile for it. ``ConfigError`` when the
    chosen model is not offered. ``kept``: the roles whose model an open Run took from the
    profile itself; it runs to its end on that model when the Admin changes the profile's."""
    name = PROFILE_OF[role]
    found = await opened(db, secret_box, name)
    if found is None:
        return None
    row, api_key = found
    model = values[f"{PREFIX[name]}.model"] or row.model
    if PREFIX[name] not in kept and model not in offered(row, values, name):
        raise ConfigError(
            f"the model {model} is not offered by the Platform for the {PREFIX[name]}: choose "
            "another in the settings; an open Run keeps its model, so finish it first"
        )
    extra = row.extra or {}
    effort = values[f"{PREFIX[name]}.effort"] or extra.get("reasoning_effort")
    return AgentConfig(
        base_url=row.base_url,
        model=model,
        api_key=api_key,
        reasoning_effort=effort if effort in EFFORTS else DEFAULT_EFFORT,
        api=extra["api"] if extra.get("api") in APIS else APIS[0],
    )


async def seed_profiles(session_factory, secret_box) -> None:
    """Fill the Platform's model profiles from the LOGOS_AGENT_* environment when it has none:
    a first start. A profile an admin saved, or an earlier start seeded, is never changed."""
    try:
        agent = AgentConfig.from_env()
    except ConfigError:
        return
    async with session_factory() as db:
        if await db.scalar(select(ModelProfile.id).limit(1)) is not None:
            return
        if secret_box is None:
            log.error("the agents' model is not saved: CONNECTION_SECRET_KEY is not set")
            return
        for name, config in (("stage", agent), ("review", agent.critic())):
            if config is None:
                continue
            db.add(
                ModelProfile(
                    role=name,
                    scope="global",
                    provider="openai_compatible",
                    base_url=config.base_url,
                    model=config.model,
                    extra={"reasoning_effort": config.reasoning_effort, "api": config.api},
                )
            )
            last = await db.scalar(
                select(CredentialVersion.version)
                .where(CredentialVersion.role == name)
                .order_by(CredentialVersion.version.desc())
                .limit(1)
            )
            db.add(
                CredentialVersion(
                    role=name,
                    version=(last or 0) + 1,
                    ciphertext=secret_box.seal({"api_key": config.api_key}),
                    state="active",
                )
            )
        try:
            await db.commit()
        except IntegrityError:  # another process seeded them first
            await db.rollback()
