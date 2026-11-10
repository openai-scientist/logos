"""The pure parts of the fault-injection script: the check of lost or doubled counts, the cases read
from compose files, and which cases may end in ENGINE_RESTARTS."""

from pathlib import Path

import chaos
from chaos import Snapshot


def cost(seq: int, sid: str, input_tokens: int, output_tokens: int) -> dict:
    usage = {"stage": {"input_tokens": input_tokens, "output_tokens": output_tokens}}
    return {"seq": seq, "type": "run.cost", "stage_run_id": sid, "payload": {"usage": usage}}


def clean() -> Snapshot:
    return Snapshot(
        stage_tokens={"s1": 150},
        engine_runs={"s1": "e1"},
        run_tokens=150,
        events=[cost(1, "s1", 100, 20), cost(2, "s1", 120, 30)],
        artifacts=[{"id": "a1", "stage_run_id": "s1", "filename": "x.json", "version": 1}],
    )


def test_a_clean_run_has_no_problem() -> None:
    assert chaos.find_problems(clean(), clean()) == []


def test_a_doubled_stage_count_is_found() -> None:
    after = clean()
    after.stage_tokens["s1"] = 300
    after.run_tokens = 300
    assert any("doubled tokens" in p for p in chaos.find_problems(None, after))


def test_a_lost_stage_count_is_found() -> None:
    after = clean()
    after.stage_tokens["s1"] = 120
    after.run_tokens = 120
    problems = chaos.find_problems(clean(), after)
    assert any("lost tokens: 120 counted" in p for p in problems)
    assert any("lost tokens: 150 before the fault" in p for p in problems)


def test_a_duplicate_event_seq_is_found() -> None:
    after = clean()
    after.events.append(after.events[-1])
    assert any("seq 2 appears 2 times" in p for p in chaos.find_problems(None, after))


def test_an_artifact_listed_twice_is_found() -> None:
    after = clean()
    after.artifacts.append({**after.artifacts[0], "id": "a2"})
    assert any("exists 2 times" in p for p in chaos.find_problems(None, after))


def test_events_and_artifacts_gone_after_the_fault_are_found() -> None:
    after = clean()
    after.events.pop()
    after.artifacts.clear()
    problems = chaos.find_problems(clean(), after)
    assert any("events from before the fault are gone" in p for p in problems)
    assert any("artifacts from before the fault are gone" in p for p in problems)


def test_the_verdict_fails_a_fault_never_injected_and_an_unstated_end() -> None:
    allowed = chaos.allowed_ends("engine", "kill", 1)
    kwargs = {"kills": 1, "allowed": allowed, "problems": []}
    assert chaos.judge(reached=True, kills_done=1, end="completed", **kwargs)[0] == chaos.PASS
    assert chaos.judge(reached=False, kills_done=0, end="completed", **kwargs)[0] == chaos.FAIL
    assert chaos.judge(reached=True, kills_done=1, end="failed:ENGINE_RESTARTS", **kwargs)[0] == (
        chaos.FAIL
    )


def test_only_a_hard_killed_engine_killed_three_times_may_reach_the_restart_limit() -> None:
    assert chaos.can_reach_restart_limit("engine", "kill", chaos.MAX_RESTARTS)
    assert not chaos.can_reach_restart_limit("engine", "kill", chaos.MAX_RESTARTS - 1)
    assert not chaos.can_reach_restart_limit("engine", "restart", 5)
    assert not chaos.can_reach_restart_limit("api", "kill", 5)


def test_the_cases_come_from_the_compose_file(tmp_path: Path) -> None:
    compose = tmp_path / "compose.yml"
    compose.write_text(
        """
services:
  db:
    image: postgres
  management:
    environment:
      DATABASE_URL: postgresql+asyncpg://u:p@db:5432/platform
      ENGINES: '{"hypothesis":{"base_url":"http://hyp:8000"}}'
      PIPELINES: '{"dataset_first":[{"stage_key":"hypothesis","engine":"hypothesis"}]}'
  hyp:
    image: engine
""",
        encoding="utf-8",
    )
    stack = chaos.read_stack([compose])
    assert stack.stages == ("hypothesis",)
    roles = {c.service: c.role for c in chaos.build_cases(stack)}
    assert roles == {"db": "database", "management": "api", "hyp": "engine", "runner": "runner"}
    assert [c.key for c in chaos.build_cases(stack, "hyp:hypothesis")] == ["hyp:hypothesis"]
