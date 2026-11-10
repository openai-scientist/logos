"""The coding-agent rival: tool loop, limits, nudges, saved scripts and the rerun of numbers."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import pytest
from fakes.scripted import FakeLiterature, ScriptedModel, paper

from logos_eval.rival import (
    NUDGES,
    PROMPT_PATH,
    Limits,
    RivalError,
    prompt_sha256,
    run_rival,
    save_outcome,
)
from logos_eval.rival.cli import read_credentials

PRINTS = 'print("estimate 0.25 ci 0.1 0.4 p 0.003")'
LATER = "print('another look')"
BETTER = 'print("estimate 0.5 ci 0.2 0.8 p 0.001")'


def py(code: str) -> str:
    return f"I run this.\n```python\n{code}\n```"


def act(**action: object) -> str:
    return f"```action\n{json.dumps(action)}\n```"


def final(**changes: object) -> str:
    fields = {
        "tool": "final",
        "outcome": "y",
        "exposure": "x",
        "estimate": 0.25,
        "ci_low": 0.1,
        "ci_high": 0.4,
        "p": 0.003,
        "conclusion": "y rises with x.",
        "script": "scripts/001.py",
        "status": "tested",
    }
    return act(**{**fields, **changes})


@pytest.fixture
def table(tmp_path: Path) -> Path:
    path = tmp_path / "t.csv"
    path.write_text("x,y\n1,2\n2,3\n3,5\n", encoding="utf-8")
    return path


async def rival(
    tmp_path: Path,
    table: Path,
    model: ScriptedModel,
    *,
    literature: FakeLiterature | None = None,
    blocked: tuple[str, ...] = (),
    limits: Limits | None = None,
    clock=None,
):
    kwargs = {"clock": clock} if clock else {}
    return await run_rival(
        model=model,
        table=table,
        problem="Does x raise y?",
        workspace=tmp_path / "ws",
        literature=literature or FakeLiterature(),
        blocked_dois=blocked,
        limits=limits or Limits(nudges=0),
        **kwargs,
    )


def last_user(model: ScriptedModel, reply: int) -> str:
    """What the agent was told after its reply number ``reply`` (it opens the next call)."""
    return model.calls[reply + 1][-1]["content"]


async def test_tool_loop_runs_saved_scripts_and_returns_what_they_print(tmp_path, table):
    model = ScriptedModel(
        [
            py("import pandas as pd\nprint(len(pd.read_csv('data.csv')))"),
            act(tool="write_file", path="notes/a.txt", content="plan"),
            act(tool="read_file", path="notes/a.txt"),
            act(tool="read_file", path="../outside.txt"),
            py(PRINTS),
            final(script="scripts/002.py"),
        ]
    )
    outcome = await rival(tmp_path, table, model)
    assert "stdout:\n3" in last_user(model, 0)  # the script saw the table copy
    assert last_user(model, 1).startswith("Written.")
    assert last_user(model, 2).startswith("plan")
    assert "outside the workspace" in last_user(model, 3)
    ws = tmp_path / "ws"
    assert (ws / "scripts/001.py").read_text(encoding="utf-8").startswith("import pandas")
    assert (ws / "scripts/002.py").read_text(encoding="utf-8") == PRINTS + "\n"
    assert outcome.scripts == ["scripts/001.py", "scripts/002.py"]
    assert outcome.answer["status"] == "tested"
    assert outcome.answer["source"] == "scripts/002.py"
    assert outcome.answer["sign"] == "positive"
    assert outcome.stop == "done"


async def test_a_number_the_rerun_prints_passes(tmp_path, table):
    model = ScriptedModel([py(PRINTS), final(estimate=0.3)])  # 0.3 is 0.25 to one decimal
    outcome = await rival(tmp_path, table, model)
    assert outcome.answer["estimate"] == 0.3
    assert outcome.rerun["absent"] == []


async def test_a_number_absent_from_the_rerun_fails_the_answer(tmp_path, table):
    model = ScriptedModel([py(PRINTS), final(estimate=0.26), py(LATER)])
    outcome = await rival(tmp_path, table, model, limits=Limits(max_tokens=300, nudges=0))
    assert outcome.answer["status"] == "no_answer"
    assert "estimate" in outcome.answer["conclusion"]
    assert outcome.rerun["absent"] == ["estimate"]
    assert "Final answer failed" in last_user(model, 1)


async def test_the_agent_can_repair_a_failed_answer(tmp_path, table):
    model = ScriptedModel([py(PRINTS), final(p=0.5), final()])
    outcome = await rival(tmp_path, table, model)
    assert outcome.answer["status"] == "tested"
    assert outcome.answer["p"] == 0.003


async def test_a_script_that_prints_a_number_once_fails_on_the_rerun(tmp_path, table):
    once = (
        "import os\n"
        "if not os.path.exists('seen'):\n"
        "    open('seen', 'w').close()\n"
        "    print('estimate 0.25 ci 0.1 0.4 p 0.003')\n"
    )
    model = ScriptedModel([py(once), final(), py(LATER)])
    outcome = await rival(tmp_path, table, model, limits=Limits(max_tokens=300, nudges=0))
    assert outcome.answer["status"] == "no_answer"
    assert set(outcome.rerun["absent"]) == {"estimate", "ci_low", "ci_high", "p"}


async def test_a_final_with_an_unsaved_script_or_a_bad_shape_is_refused(tmp_path, table):
    model = ScriptedModel(
        [
            final(script="scripts/009.py"),
            final(ci_low=0.9),
            final(p=1.5),
            final(estimate="big"),
            final(conclusion=" "),
        ]
    )
    outcome = await rival(tmp_path, table, model, limits=Limits(max_tokens=500, nudges=0))
    assert "not a saved script" in last_user(model, 0)
    assert "ci_low is above ci_high" in last_user(model, 1)
    assert "p must be between 0 and 1" in last_user(model, 2)
    assert "estimate must be a finite number" in last_user(model, 3)
    assert outcome.answer["status"] == "no_answer"


async def test_nothing_tested_needs_no_script(tmp_path, table):
    model = ScriptedModel([final(status="nothing_tested", conclusion="the table cannot say")])
    outcome = await rival(tmp_path, table, model)
    assert outcome.answer == {
        "status": "nothing_tested",
        "conclusion": "the table cannot say",
        "source": "",
    }


async def test_the_token_budget_stops_the_run_with_no_answer(tmp_path, table):
    model = ScriptedModel([py(LATER)] * 5, tokens=400)
    outcome = await rival(tmp_path, table, model, limits=Limits(max_tokens=1000, nudges=0))
    assert len(model.calls) == 3  # 400, 800, 1200: the third reply crosses the limit
    assert outcome.stop == "budget"
    assert outcome.tokens == 1200
    assert outcome.answer["status"] == "no_answer"


async def test_the_budget_stop_keeps_the_last_verified_answer(tmp_path, table):
    model = ScriptedModel([py(PRINTS), final(), py(LATER), py(LATER)], tokens=250)
    outcome = await rival(tmp_path, table, model, limits=Limits(max_tokens=900, nudges=3))
    assert outcome.stop == "budget"
    assert outcome.answer["status"] == "tested"
    assert outcome.answer["estimate"] == 0.25


async def test_the_time_limit_stops_the_run(tmp_path, table):
    ticks = iter(range(0, 10_000, 100))
    model = ScriptedModel([py(LATER)] * 10)
    outcome = await rival(
        tmp_path,
        table,
        model,
        limits=Limits(max_seconds=250, nudges=0),
        clock=lambda: float(next(ticks)),
    )
    assert outcome.stop == "time"
    assert len(model.calls) < 10
    assert outcome.answer["status"] == "no_answer"


async def test_at_most_three_fixed_nudges_and_no_fourth(tmp_path, table):
    model = ScriptedModel([py(PRINTS), final(), final(), final(), final()])
    outcome = await rival(tmp_path, table, model, limits=Limits())
    assert len(model.calls) == 5  # a fourth nudge would have asked for a sixth reply
    assert outcome.nudges == 3
    assert outcome.stop == "done"
    for call, nudge in zip((1, 2, 3), NUDGES, strict=True):
        assert nudge in last_user(model, call)
    assert outcome.messages[-1]["role"] == "assistant"  # the end sends no fourth nudge


async def test_a_nudge_lets_the_agent_change_its_answer(tmp_path, table):
    again = final(script="scripts/002.py", estimate=0.5, ci_low=0.2, ci_high=0.8, p=0.001)
    model = ScriptedModel([py(PRINTS), final(), py(BETTER), again, again])
    outcome = await rival(tmp_path, table, model, limits=Limits(nudges=2))
    assert outcome.answer["estimate"] == 0.5
    assert outcome.nudges == 2


async def test_without_nudges_the_first_verified_answer_ends_the_run(tmp_path, table):
    model = ScriptedModel([py(PRINTS), final()])
    outcome = await rival(tmp_path, table, model)
    assert outcome.nudges == 0
    assert len(model.calls) == 2


async def test_malformed_replies_end_the_run_and_a_good_one_resets_the_count(tmp_path, table):
    bad = "no block here"
    ended = ScriptedModel([bad] * 5)
    outcome = await rival(tmp_path, table, ended)
    assert outcome.stop == "format_errors"
    resumed = ScriptedModel(
        [bad] * 4 + [py(LATER)] + [bad] * 4 + [py(PRINTS), final(script="scripts/002.py")]
    )
    outcome = await rival(tmp_path / "again", table, resumed)
    assert outcome.stop == "done"


async def test_each_kind_of_malformed_reply_gets_its_own_message(tmp_path, table):
    two_blocks = "```python\na\n```\n```python\nb\n```"
    model = ScriptedModel([two_blocks, act(tool="nope"), "```action\n{\n```", py(LATER)])
    await rival(tmp_path, table, model, limits=Limits(max_tokens=400, nudges=0))
    assert "exactly one fenced block" in last_user(model, 0)
    assert "Unknown tool" in last_user(model, 1)
    assert "not valid JSON" in last_user(model, 2)


async def test_a_script_over_its_time_limit_is_stopped(tmp_path, table):
    model = ScriptedModel([py("import time\ntime.sleep(30)"), py(LATER)])
    outcome = await rival(
        tmp_path, table, model, limits=Limits(max_tokens=200, script_seconds=1, nudges=0)
    )
    assert "stopped after" in last_user(model, 0)
    assert outcome.stop == "budget"


async def test_literature_hides_blocked_dois_and_shows_the_rest(tmp_path, table):
    papers = [paper("Blocked study", "10.1/aaa"), paper("Open study", "10.1/bbb")]
    lit = FakeLiterature(papers)
    model = ScriptedModel(
        [act(tool="literature", queries=["x and y"], limit=5), py(LATER)], tokens=200
    )
    await rival(
        tmp_path,
        table,
        model,
        literature=lit,
        blocked=("https://doi.org/10.1/AAA",),
        limits=Limits(max_tokens=400, nudges=0),
    )
    seen = last_user(model, 0)
    assert "Open study" in seen
    assert "doi:10.1/bbb" in seen
    assert "Blocked study" not in seen
    assert lit.queries == [["x and y"]]


async def test_a_missing_model_literature_or_table_is_an_error(tmp_path, table):
    space = tmp_path / "w"
    with pytest.raises(RivalError, match="needs a model"):
        await run_rival(
            model=None, table=table, problem="p", workspace=space, literature=FakeLiterature()
        )
    with pytest.raises(RivalError, match="literature"):
        await run_rival(
            model=ScriptedModel([]), table=table, problem="p", workspace=space, literature=None
        )
    with pytest.raises(RivalError, match="cannot be read"):
        await rival(tmp_path, tmp_path / "absent.csv", ScriptedModel([]))


async def test_the_output_carries_the_prompt_hash(tmp_path, table):
    model = ScriptedModel([py(PRINTS), final()])
    limits = Limits(nudges=0)
    outcome = await rival(tmp_path, table, model, limits=limits)
    out = tmp_path / "out"
    save_outcome(outcome, out, limits)
    run = json.loads((out / "run.json").read_text(encoding="utf-8"))
    expected = hashlib.sha256(PROMPT_PATH.read_bytes()).hexdigest()
    assert run["prompt_sha256"] == expected == prompt_sha256()
    assert run["limits"]["max_tokens"] == 2_300_000
    assert run["limits"]["max_seconds"] == 34 * 60
    answer = json.loads((out / "answer.json").read_text(encoding="utf-8"))
    assert answer["source"] == "scripts/001.py"
    assert model.calls[0][0]["content"] == PROMPT_PATH.read_text(encoding="utf-8")


def test_the_key_comes_in_on_standard_input_and_a_missing_one_is_an_error():
    model = {"provider": "openai_compatible", "base_url": "http://g/v1", "model": "m"}
    good = json.dumps({"model": {**model, "api_key": "k"}, "literature_keys": {"openalex": "o"}})
    config, keys = read_credentials(io.StringIO(good))
    assert config.model == "m"
    assert keys == {"openalex": "o"}
    with pytest.raises(RivalError, match="no api_key"):
        read_credentials(io.StringIO(json.dumps({"model": model})))
    with pytest.raises(RivalError, match="standard input"):
        read_credentials(io.StringIO("{}"))
