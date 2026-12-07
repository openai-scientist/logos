"""``--skills off``: the LOGOS arm whose agents read no Skill, under its own name, against a
recorded platform (no network, no model). A platform that still lists Skills is refused."""

from __future__ import annotations

import httpx
import pytest
from test_value_arms import CONNECTION, Platform

from logos_eval.s1.meter import AdapterError
from logos_eval.value_bench import __main__ as cli
from logos_eval.value_bench import arms, run


class NoSkills(Platform):
    """A platform started with ``LOGOS_AGENT_SKILLS=off``: its Workspace lists no Skill."""

    def __call__(self, request):
        if request.url.path.endswith("/data/skills"):
            return self.ok([])
        return super().__call__(request)


class WithSkills(Platform):
    def __call__(self, request):
        if request.url.path.endswith("/data/skills"):
            return self.ok([{"name": "codes-and-zeros", "when": "a code"}])
        return super().__call__(request)


@pytest.fixture(autouse=True)
def prices(monkeypatch):
    monkeypatch.setenv("BENCH_USD_PER_MTOK_INPUT", "1")
    monkeypatch.setenv("BENCH_USD_PER_MTOK_OUTPUT", "10")


def test_skills_off_selects_the_logos_arm_without_skills(monkeypatch, capsys):
    asked = {}

    def fake_run(set_name, arm, repeats, out, approval, chosen=None):
        asked.update(set=set_name, arm=arm, chosen=chosen)
        return "report", True

    monkeypatch.setattr(run, "run", fake_run)
    assert cli.main(["run", "--arm", "logos", "--set", "dev", "--skills", "off"]) == 0
    assert asked == {"set": "dev", "arm": "logos_skills_off", "chosen": arms.SKILLS_OFF}
    assert cli.main(["run", "--arm", "library", "--skills", "off"]) == 2
    assert "--skills off" in capsys.readouterr().err


def test_skills_off_runs_on_a_platform_without_skills(small):
    _, root, _, _ = small
    folder = root / "arm" / "t_renewal"
    done = arms.logos(folder, CONNECTION, transport=httpx.MockTransport(NoSkills()), skills=False)
    assert done["drop"] == ["followup_score"] and done["cv"] == "random"
    with pytest.raises(AdapterError, match="LOGOS_AGENT_SKILLS=off"):
        arms.logos(folder, CONNECTION, transport=httpx.MockTransport(WithSkills()), skills=False)
