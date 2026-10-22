"""Only the drafting roles that frame or design may ask the researcher."""

import contextlib

import pytest

from logos_experiment_design.agents.prompts import ASKING_ROLES
from logos_experiment_design.agents.tools import run_specialist
from logos_experiment_design.config import RunConfig
from tests.support.providers import Scripted
from tests.support.stores import store_for


def _tool_names(tmp_path, role):
    llm = Scripted([[("submit", {"markdown": "P"})]] * 3)
    # a role may reject the stub submission; the tools were sent by then
    with contextlib.suppress(Exception):
        run_specialist(role, store_for(tmp_path), llm, RunConfig(), {}, [])
    assert llm.tools, role
    return {t["function"]["name"] for t in llm.tools[0]}


@pytest.mark.parametrize(
    "role", ["framing", "design", "methodologist", "skeptic", "revision", "indexer"]
)
def test_only_framing_and_design_get_ask_user(tmp_path, role):
    names = _tool_names(tmp_path, role)
    assert ("ask_user" in names) == (role in {"framing", "design"})


def test_asking_roles_are_framing_and_design():
    assert frozenset({"framing", "design"}) == ASKING_ROLES
