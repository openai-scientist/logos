"""What an assistant is told and what it is given agree: a live study stood still because the
instructions named a tool nobody had handed over."""

import re
from types import SimpleNamespace
from unittest.mock import MagicMock
from uuid import uuid4

import pytest
from agents.models.interface import Model
from logos_agent import Role

from management.main import app  # noqa: F401 - the app's own import order
from management.workspace import turns
from management.workspace.models import AgentSession, Workspace

NAMED = re.compile(r"\b(?:data|question|design|execution)_[a-z]+(?:_[a-z]+)*\b")
#: names in the texts that are no tools: parameters, fields and record kinds
NO_TOOL = {"question_id", "design_id", "question_type", "data_type", "data_generation"}


class _Model(Model):
    model = "x"

    async def get_response(self, *args, **kwargs): ...

    def stream_response(self, *args, **kwargs): ...


@pytest.mark.parametrize("kind", ["data", "question", "design", "execution"])
def test_every_tool_the_texts_name_is_handed_over(kind, monkeypatch):
    monkeypatch.setattr(turns, "memory_of", lambda *a, **k: None)
    workspace = Workspace(id=uuid4(), project_id=uuid4(), kind=kind)
    session = AgentSession(
        id=uuid4(), workspace_id=workspace.id, role=Role.ASSISTANT, status="idle"
    )
    state = SimpleNamespace(
        workspace_toolkits=None, session_factory=MagicMock(), settings=MagicMock()
    )
    runtime = turns.build_runtime(state, workspace, session, uuid4(), model=_Model(), in_run=True,
                                  min_cell=5)  # fmt: skip
    given = {t.name for t in runtime.agent.tools}
    texts = [runtime._own, *(t.description or "" for t in runtime.agent.tools)]
    named = {n for text in texts for n in NAMED.findall(text) if n.startswith(f"{kind}_")}
    # the shell adds its own tools with the sandbox, which this test does not start
    assert named - given - NO_TOOL - {"data_load_outcome"} == set()
