"""The real management app on a local port, its models scripted and its sandbox a folder: run with
``services/management`` as the working directory. Prints where it listens and the cookie of a
signed-in researcher, then serves until it is stopped, or for a quarter of an hour.

``blank``: an empty platform; the assistant of a data Workspace asks one question, then stops.
``locked``: a project whose family of two designs is locked and handed on.
``rechecked``: the critique of a Data Workspace raises two findings that block publishing; the
person decides each through the platform's route."""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
import tempfile
from pathlib import Path
from uuid import uuid4

sys.path.insert(0, os.getcwd())

import uvicorn  # noqa: E402
from agents.testing import assistant_message, function_call  # noqa: E402


async def locked(harness, client) -> dict:
    """What ``test_execution_workspace`` does before its link: two designs locked as one family."""
    import pytest

    from tests.integration.workspace import test_execution_workspace as steps

    with pytest.MonkeyPatch.context() as patch:
        handoff = steps.data_service.handoff

        def confirmed(record, *args, **kwargs):
            document = handoff(record, *args, **kwargs)
            document["readiness"] = {**document["readiness"], "level": "confirmation"}
            return document

        # kept for the life of this process: the app reads the handoff again later
        steps.data_service.handoff = confirmed
        s = await steps.study(harness, client, steps=[[assistant_message("Read.")]] * 60)
        _, design, key, views = await steps._family(harness, client, s, patch)
    for view in views:
        await steps._lock(harness, design, view, s.session["user"]["id"])
    url = f"{s.base}/{design['id']}/design/families/{key}/hand-on"
    done = await client.post(url, headers=s.headers)
    assert done.status_code == 201, done.text
    return {"project": s.project["id"], "workspace": design["id"]}


async def blank(harness, client) -> dict:
    from tests.integration.workspace.helpers import study
    from tests.integration.workspace.test_workspace_data_agent import ask

    call = function_call("ask_researcher", ask("Keep some rows?", ["yes", "no"]), call_id="q1")
    await study(harness, client, steps=[[call], *[[assistant_message("I stop here.")]] * 20])
    del harness.app.state.workspace_toolkits
    return {}


async def rechecked(harness, client) -> dict:
    from agents.testing import ModelStep, ScriptedModel
    from logos_agent import Role

    from tests.integration.workspace.helpers import study

    await study(harness, client)
    del harness.app.state.workspace_toolkits

    holdout, dependence = (
        "The sealed part holds no outcome to explore.",
        "Neighbouring rows depend on each other.",
    )

    def critic_step(call):
        """The critic decides from what it was sent, so a critique started again goes the same
        way: the blind analysis, then the library's findings read, then one difference for each
        text it has not raised yet, citing a finding it was shown."""
        sent = str(call.input)
        if "critic_disagree" not in {t.name for t in call.tools}:
            return [assistant_message("Blind analysis done.")]
        # the first id the library's findings were read with (keys of "findings")
        found = re.findall(r'findings\\*": \{\\*"([^"\\]+)', sent)
        if not found:
            if "critic_library_findings" in sent:
                return [assistant_message("No finding to cite.")]
            return [function_call("critic_library_findings", {}, call_id=_new("library"))]
        for text in (holdout, dependence):
            if text not in sent:
                return [function_call("critic_disagree", {
                    "kind": "missed", "rule": "no_peeking", "text": text,
                    "critic_evidence": [found[0]],
                    "assistant_evidence": [], "severity": "high",
                    "blocking_purposes": ["predict_or_test"],
                    "clear_when": "Record it as a limitation of the handoff.",
                }, call_id=_new("disagree"))]  # fmt: skip
        return [assistant_message("Comparison done.")]

    critic = ScriptedModel([ModelStep(responder=critic_step)] * 200)
    critic.model = "critic-model"
    harness.app.state.workspace_models = lambda role: critic if role == Role.CRITIC else None
    return {}


def _new(name: str) -> str:
    return f"{name}-{uuid4().hex[:8]}"


def patient(app):
    """The app, never told that a reader of an event stream left: its test database is one
    connection, which the cancelled stream would close for everybody."""

    async def call(scope, receive, send):
        if scope.get("path", "").endswith("/events"):

            async def receive():
                await asyncio.Event().wait()

        await app(scope, receive, send)

    return call


def a_connection_for_each(folder: Path) -> None:
    """The harness shares one in-memory connection: with the real app's work running side by side,
    a read that closes rolls back what a turn is writing, and the turn never ends. Here each
    session has its own connection to a file, and writers wait for each other."""
    from management.audit.chain import PENDING
    from management.audit.models import AuditChainHead
    from sqlalchemy import event, update
    from sqlalchemy.ext.asyncio import create_async_engine
    from sqlalchemy.orm import Session

    from tests.helpers import harness

    def engine(_url, **_kw):
        made = create_async_engine(
            f"sqlite+aiosqlite:///{(folder / 'platform.db').as_posix()}",
            connect_args={"timeout": 60}, pool_size=30,
        )  # fmt: skip

        @event.listens_for(made.sync_engine, "connect")
        def wal(connection, _record) -> None:
            connection.cursor().execute("PRAGMA journal_mode=WAL")

        return made

    harness.create_async_engine = engine

    @event.listens_for(Session, "before_commit", insert=True)
    def head_is_locked(session) -> None:
        """Postgres locks the head of the audit chain as it is read; SQLite locks at a write."""
        if session.info.get(PENDING):
            hold = update(AuditChainHead).values(seq=AuditChainHead.seq)
            session.execute(hold, execution_options={"synchronize_session": False})


async def main(mode: str, port: int) -> None:
    from tests.helpers.harness import ORIGIN, open_harness

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        a_connection_for_each(Path(folder))
        async with open_harness(Path(folder)) as harness, harness.client() as client:
            found = await {"blank": blank, "locked": locked, "rechecked": rechecked}[mode](
                harness, client
            )
            cookies = {c.name: c.value for c in client.cookies.jar}
            config = uvicorn.Config(
                patient(harness.app), port=port, log_level="error", lifespan="off"
            )
            server = uvicorn.Server(config)
            serving = asyncio.create_task(server.serve())
            while not server.started:
                await asyncio.sleep(0.05)
            print(json.dumps({"cookies": cookies, "origin": ORIGIN, **found}), flush=True)
            await asyncio.wait([serving], timeout=900)
            os._exit(0)


asyncio.run(main(sys.argv[1], int(sys.argv[2])))
