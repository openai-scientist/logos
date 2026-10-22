import json
from pathlib import Path

import pytest

from logos_eval.trajectory import main, read_segments, summarise


def _write(path: Path, records: list[dict], tail: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r) + "\n" for r in records) + tail, encoding="utf-8")


def _chat(turn: int, prompt: int, projected: int, cached: int, charged: int, reason="stop") -> dict:
    return {
        "op": "chat",
        "turn": turn,
        "projected_prompt": projected,
        "reply": {"content": "", "tool_calls": [], "finish_reason": reason},
        "usage": {"prompt": prompt, "completion": 5, "cached": cached},
        "charged": charged,
    }


def _logs(tmp_path: Path) -> Path:
    _write(
        tmp_path / "a" / "agent-scout.log.jsonl",
        [
            {"op": "invoke_agent", "agent": "scout", "key": "k"},
            _chat(1, 100, 50, 20, 105, reason="length"),
            {"op": "tool", "turn": 1, "tool": "search", "ok": True},
            {"op": "tool", "turn": 1, "tool": "search", "ok": False, "memo_of": "x"},
            {"op": "tool", "turn": 1, "tool": "recall", "ok": True},
            {"op": "clear", "turn": 2, "ids": ["a", "b"]},
            _chat(2, 100, 100, 60, 105),
            {"op": "tool", "turn": 2, "tool": "finish", "accepted": False},
            {"op": "tool", "turn": 3, "tool": "finish", "accepted": True},
            {"op": "done", "stopped": "finished", "reason": "", "turns": 3, "tokens": 300},
        ],
    )
    _write(
        tmp_path / "b" / "agent-scout.log.jsonl",
        [
            {"op": "invoke_agent", "agent": "scout", "key": "k2"},
            _chat(1, 200, 200, 0, 210),
            {"op": "call_failed", "turn": 2, "error": "boom", "charged": 10},
            {"op": "suspend", "reason": "paused"},
            {"op": "resume", "from_turn": 2, "pending": []},
        ],
        tail='{"op": "tool", "tu',
    )
    return tmp_path


def test_summary_numbers(tmp_path: Path) -> None:
    segments = read_segments(_logs(tmp_path))
    assert len(segments) == 2
    row = summarise(segments)["scout"]
    assert row["runs"] == 2
    assert row["stopped"] == {"finished": 1, "open": 1}
    assert row["mean_turns"] == 3
    assert row["tokens_p50"] == 260  # 300, and 220 charged by the open run
    assert row["rejection_rate"] == 0.5
    assert row["tool_error_rate"] == 1 / 3
    assert row["memo_hit_rate"] == 1 / 3
    assert (row["truncated"], row["cleared"], row["recalls"], row["resumes"]) == (1, 2, 1, 1)
    assert row["failed_calls"] == 1
    assert row["cache_share"] == 80 / 400
    assert row["projection_error"] == 1.0  # ratios 0.5, 1.0, 1.0


def test_cli_json_parses(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main([str(_logs(tmp_path)), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["scout"]["runs"] == 2
    assert main([str(tmp_path)]) == 0
    assert "scout" in capsys.readouterr().out


def test_a_plain_call_gets_its_own_row(tmp_path: Path) -> None:
    lines = [
        {"op": "invoke_agent", "agent": "word", "kind": "call", "key": "w"},
        {"op": "done", "stopped": "finished", "turns": 1, "tokens": 5},
    ]
    (tmp_path / "agent-w.log.jsonl").write_text("".join(json.dumps(r) + "\n" for r in lines))
    assert list(summarise(read_segments(tmp_path))) == ["call:word"]
