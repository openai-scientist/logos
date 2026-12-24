"""The configuration a Workspace works under: what its three scopes resolve to, the copy a Run is
opened with, and the models the agents run on.

A setting that says how the study is done (``Setting.applies == "run"``) is copied into the Run's
first record and read from there until the Run ends: a change made meanwhile is the next Run's. A
setting that says how the agent works with the researcher holds from its next turn.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

from logos_agent import AgentConfig, ConfigError, Role, build_model
from logos_agent.config import ensure_api
from sqlalchemy.ext.asyncio import AsyncSession

from management.configuration.agent_models import config_of
from management.configuration.catalogue import CATALOGUE, EXPECTATIONS
from management.configuration.resolve import effective
from management.configuration.store import digest_of
from management.core.errors import APIError
from management.workspace.model_errors import watched_client
from management.workspace.models import Workspace
from management.workspace.record import study_reads

#: The event that says why a Run did less than was expected of it.
EXPLAINED = "run.expectation_explained"

EXPLAIN = {
    "brief": "Explain briefly: give the result and what it rests on, and no more unless asked.",
    "teaching": (
        "The researcher wants to learn as the work goes. Before a step, say the idea behind it "
        "and why it comes now, in plain words and on their own data; where a result is theirs to "
        "judge, ask what they expect before you show it; after it, say what it changes. Explain "
        "a notion once, then build on it."
    ),
}


@dataclass(frozen=True)
class InUse:
    """The values a Workspace works under now. ``opened`` is when its open Run started, else
    now: a window of years is counted from it."""

    values: Mapping[str, Any]
    opened: datetime
    #: the roles (``agent``, ``critic``) whose model the open Run took from the Platform's
    #: profile, no scope having chosen one: the Run keeps it if the Admin changes the profile
    kept: frozenset[str] = frozenset()

    def __getitem__(self, key: str) -> Any:
        return self.values[key]

    @property
    def year_min(self) -> int:
        """The first year a search may return; 0 for any."""
        years = self.values["literature.recent_years"]
        return 0 if years is None else self.opened.year - years


async def in_use(db: AsyncSession, workspace: Workspace) -> InUse:
    """What the open Run was opened with, and, for what holds at once or with no Run open, what
    the scopes say now. A Run opened before Runs kept a copy reads the scopes."""
    from management.workspace.runs import open_run

    now = await effective(db, workspace.project_id, workspace.id)
    run = await open_run(db, workspace.id)
    if run is None:
        return InUse(now.values, datetime.now(UTC))
    copy = run.data.get("configuration") or {}
    frozen, origin = copy.get("values") or {}, copy.get("from") or {}
    kept = frozenset(
        prefix
        for prefix in ("agent", "critic")
        if frozen.get(f"{prefix}.model") and origin.get(f"{prefix}.model") in (None, "default")
    )
    return InUse({**now.values, **frozen}, run.started.created_at, kept)


async def mode_of(db: AsyncSession, workspace: Workspace) -> str:
    """How far the Workspace's agent goes by itself (``agent.mode``): one mode for its every
    session, its checks and the work code starts for it."""
    return (await in_use(db, workspace))["agent.mode"]


async def choose_mode(
    db: AsyncSession, app_state, workspace: Workspace, mode: str, user_id: UUID | None
) -> str:
    """Make ``mode`` the Workspace's own (the next version of its configuration) when another
    holds now; once it is written, ``follow_mode`` has its running turns follow it. Returns the
    mode that held before."""
    from management.configuration import resolve, store
    from management.configuration.catalogue import WORKSPACE

    before = await mode_of(db, workspace)
    if before != mode:
        head = await store.head(db, WORKSPACE, str(workspace.id))
        await resolve.publish(
            db, WORKSPACE, str(workspace.id), parent_version=head.version if head else 0,
            set_={"agent.mode": mode}, unset=[], user_id=user_id,
        )  # fmt: skip
    return before


async def follow_mode(app_state, workspaces: list[Workspace]) -> None:
    """The running turns of ``workspaces`` follow the mode now in force; called once the change
    is written, as a running turn writes what it does."""
    from logos_agent import Mode
    from sqlalchemy import select

    from management.workspace.models import AgentSession
    from management.workspace.turns import turns_of

    turns = turns_of(app_state)
    for workspace in workspaces:
        async with study_reads(app_state, workspace.id) as db:
            mode = Mode(await mode_of(db, workspace))
            sessions = list(
                await db.scalars(
                    select(AgentSession.id).where(
                        AgentSession.workspace_id == workspace.id, AgentSession.role != "tutor"
                    )
                )
            )
        for session_id in sessions:
            if turns.busy(session_id):
                turns.set_mode(session_id, mode)


async def opening(db: AsyncSession, app_state, workspace: Workspace) -> dict[str, Any]:
    """The copy a Run of ``workspace`` is opened with: each value that concerns its kind, the
    scope it came from and the versions read. A model left to the Platform is named, so a later
    change of the Platform's does not reach this Run."""
    now = await effective(db, workspace.project_id, workspace.id)
    values = {
        key: now[key]
        for key, setting in CATALOGUE.items()
        if setting.applies == "run" and setting.means_something_in(workspace.kind)
    }
    if getattr(app_state, "workspace_models", None) is None:
        box = getattr(app_state, "secret_box", None)
        for role, prefix in ((Role.ASSISTANT, "agent"), (Role.CRITIC, "critic")):
            try:
                config = await config_of(db, box, role, now.values)
            except ConfigError as error:
                raise APIError(409, "MODEL_NOT_OFFERED", str(error)) from error
            if config is not None:
                values[f"{prefix}.model"] = config.model
                values[f"{prefix}.effort"] = config.reasoning_effort
    return {
        "values": values,
        "from": {key: now.origin[key] for key in values},
        "versions": dict(now.versions),
        "digest": digest_of(values),
    }


# ---- the models --------------------------------------------------------------------------------


@dataclass(frozen=True)
class AgentModel:
    """A model an agent runs on, with what each of its calls sends besides its input."""

    model: Any
    settings: Any = None

    @property
    def name(self) -> str:
        return model_name(self.model)


@dataclass(frozen=True)
class Critic:
    """The critic of every kind of Workspace. ``why`` the critique would not be independent:
    ``missing`` (no model) or ``same_model`` (the assistant's own); None when it is."""

    model: Any = None
    name: str | None = None
    why: str | None = None
    settings: Any = None


def model_name(model: Any) -> str:
    """The name a model is known by: its ``model`` id, or its type."""
    name = getattr(model, "model", None)
    return name if isinstance(name, str) else type(model).__name__


async def model_config(app_state, workspace_id: UUID, role: Role) -> AgentConfig | None:
    async with study_reads(app_state, workspace_id) as db:
        used = await in_use(db, await db.get(Workspace, workspace_id))
        return await config_of(
            db, getattr(app_state, "secret_box", None), role, used.values, kept=used.kept
        )


async def model_of(app_state, workspace_id: UUID, role: Role) -> AgentModel | None:
    """The model of ``role`` in this Workspace, or None when there is none to use.
    ``app.state.workspace_models`` (tests) replaces the Platform's. Refused when the model is not
    offered, or its endpoint does not serve the API its profile asks for."""
    factory = getattr(app_state, "workspace_models", None)
    if factory is not None:
        model = factory(role)
        return None if model is None else AgentModel(model)
    try:
        config = await model_config(app_state, workspace_id, role)
        if config is None:
            return None
        await ensure_api(config)
    except ConfigError as error:
        raise APIError(503, "AGENT_UNAVAILABLE", str(error)) from error
    refusals: dict[str, float | None] = {}
    model = build_model(config, http_client=watched_client(refusals))
    model.refusals = refusals  # read by ``model_errors.busy_error``
    return AgentModel(model, config.model_settings())


async def agent_model(app_state, workspace_id: UUID, role: Role) -> AgentModel:
    """``model_of``, refused when there is none: an agent cannot work without one."""
    found = await model_of(app_state, workspace_id, role)
    if found is None:
        raise APIError(503, "AGENT_UNAVAILABLE", "The agent model is not configured")
    return found


async def critic_of(app_state, workspace_id: UUID) -> Critic:
    critic = await model_of(app_state, workspace_id, Role.CRITIC)
    if critic is None:
        return Critic(why="missing")
    try:
        assistant = await model_of(app_state, workspace_id, Role.ASSISTANT)
    except APIError:
        assistant = None
    same = assistant is not None and assistant.name == critic.name
    return Critic(critic.model, critic.name, "same_model" if same else None, critic.settings)


# ---- what is expected of a Run -----------------------------------------------------------------


def asked(values: Mapping[str, Any]) -> dict[str, int]:
    """The amounts of work the researcher named, by setting."""
    return {key: values[key] for key in EXPECTATIONS if values.get(key) is not None}


def expectations_text(values: Mapping[str, Any]) -> str | None:
    """What the agent is told of them; None when the researcher left the amounts to it."""
    if not (wanted := asked(values)):
        return None
    lines = [f"- {CATALOGUE[key].title}: {amount} ({key})" for key, amount in wanted.items()]
    return (
        "The researcher said how much work they expect of this Run:\n"
        + "\n".join(lines)
        + "\nThese are expectations, not limits or a checklist: do more where the study needs "
        "it, and do not add empty work to reach a number. Where you end below one, say why with "
        "explain_expectation before you ask for the handoff: the researcher reads what was "
        "expected, what code counted and your reason."
    )


def requested(
    values: Mapping[str, Any], counted: Mapping[str, int], reasons: Mapping[str, str]
) -> list[dict[str, Any]]:
    """Each amount expected, what code counted in the Run, and why it is below, if it is."""
    return [
        {
            "setting": key,
            "expected": amount,
            "done": counted.get(key),
            "met": None if key not in counted else counted[key] >= amount,
            "reason": reasons.get(key),
        }
        for key, amount in asked(values).items()
    ]
