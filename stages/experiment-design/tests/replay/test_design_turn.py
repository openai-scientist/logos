"""One recorded design turn replayed through the specialist loop; a changed schema fails it."""

import json
import shutil
from pathlib import Path

import pytest
from logos_engine.testing.replay import ReplayLLM

from logos_experiment_design.agents.tools import run_specialist
from logos_experiment_design.config import RunConfig
from logos_experiment_design.contracts import WorkflowError
from tests.support.stores import store_for

RECORDED = Path(__file__).parent / "design_turn"


def test_a_recorded_design_turn_is_accepted(tmp_path):
    output = run_specialist(
        "design", store_for(tmp_path), ReplayLLM.from_dir(RECORDED), RunConfig(), {}, []
    )
    assert output.markdown.startswith("# Design")


def test_a_changed_tool_schema_fails_the_replay(tmp_path):
    changed = tmp_path / "changed"
    shutil.copytree(RECORDED, changed)
    record = json.loads((changed / "1.json").read_text(encoding="utf-8"))
    record["request"]["tools"][1]["function"]["parameters"]["properties"]["renamed"] = {}
    (changed / "1.json").write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(WorkflowError) as raised:
        run_specialist(
            "design", store_for(tmp_path), ReplayLLM.from_dir(changed), RunConfig(), {}, []
        )
    assert "properties changed" in str(raised.value.__cause__)
