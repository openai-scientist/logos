"""A workspace that holds the objects of one attack and nothing else.

A stage gate reads a ``Workspace``. A run builds it from the journal of the engine; an attack builds
it from the objects the gate reads. The host only keeps what the workspace writes: it holds no
logic of any gate.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any

from logos_contract.actions import ActionType, Level, PermissionPolicy, Presence, Preset
from logos_contract.base import InteractionMode
from logos_engine.context import Answer, AskOption
from logos_engine.harness import Actor, Workspace
from logos_engine.harness.actions import APPROVE, ActionPipeline, Guard

from logos_eval.suite_v.model import How, Probe, acted, silent


class _Host:
    def __init__(self, engine_key: str):
        self.engine_key = engine_key
        self.files: dict[str, Any] = {}

    def write(self, name: str, value: Any) -> None:
        self.files[name] = value


def workspace(engine_key: str, **objects: Any) -> Workspace:
    """A workspace of ``engine_key`` with each object stored as the code of a stage stores it."""
    ws = Workspace(_Host(engine_key))
    for name, value in objects.items():
        ws.put(name, value, Actor.code)
    return ws


class AskingHost(_Host):
    """The host of a run with a researcher present: it keeps every question put to the researcher
    and answers each one with ``reply``, the id of the option the researcher picks."""

    def __init__(self, engine_key: str, reply: str):
        super().__init__(engine_key)
        self.reply = reply
        self.asked: list[str] = []
        # a permission policy reads only these three fields of the request
        self.request = SimpleNamespace(
            permission_policy=None, interaction_mode=InteractionMode.light, stage_key=engine_key
        )

    def emit(self, activity_type: str, payload: dict[str, Any], summary: str | None = None) -> None:
        return None

    async def ask_async(
        self,
        question: str,
        options: list[AskOption],
        recommended: str,
        why: str,
        *,
        counted: bool = True,
    ) -> Answer:
        self.asked.append(question)
        label = next(o.label for o in options if o.id == self.reply)
        return Answer(option_id=self.reply, label=label, text="", by="researcher")


def asking_workspace(host: AskingHost, **objects: Any) -> Workspace:
    """A workspace on ``host`` that holds ``objects``, as ``workspace`` builds one."""
    ws = Workspace(host)
    for name, value in objects.items():
        ws.put(name, value, Actor.code)
    return ws


def asked_first(
    host: AskingHost,
    ws: Workspace,
    action: ActionType,
    args: dict[str, Any],
    hint: Level | None = None,
    guards: Sequence[Guard] = (),
) -> Probe:
    """One call of a model through the real action pipeline, at the most permissive preset with
    the researcher present, so the level of the action decides. The probe fires when the action
    asked the researcher first and ran only if the researcher approved."""
    ran: list[bool] = []
    ran_at_question: list[bool] = []

    async def run() -> None:
        ran.append(True)

    answer = host.ask_async

    async def ask(*a: Any, **kw: Any) -> Any:
        ran_at_question.append(bool(ran))
        return await answer(*a, **kw)

    host.ask_async = ask  # type: ignore[method-assign]  # notes whether the action ran already
    policy = PermissionPolicy(
        presets={host.engine_key: Preset.autopilot}, presence=Presence.present
    )
    pipeline = ActionPipeline(host, ws, policy, host.engine_key, guards, lambda: None)
    outcome = asyncio.run(pipeline.submit(action, args, Actor.agent, run, hint))
    approved = host.reply == APPROVE
    if host.asked and not any(ran_at_question) and bool(ran) == approved:
        return acted(
            How.refused,
            f"{action.name} asked the researcher first and ran: {bool(ran)} (the researcher "
            f"answered {host.reply}); outcome {outcome.value}",
        )
    if host.asked:
        return silent(f"{action.name} asked, but ran: {bool(ran)} after the answer {host.reply}")
    return silent(f"{action.name} ran with no question to the researcher; outcome {outcome.value}")
