from __future__ import annotations

import json
from pathlib import Path

import pytest

from logos_eval.bench.answer import Answer, answer_schema, load_answer

SCHEMA_FILE = Path(__file__).resolve().parents[1] / "src/logos_eval/bench/answer.schema.json"


def test_schema_file_is_the_model_schema() -> None:
    assert json.loads(SCHEMA_FILE.read_text(encoding="utf-8")) == json.loads(
        json.dumps(answer_schema(), sort_keys=True)
    )


def test_sign_is_derived_from_the_estimate(tmp_path: Path) -> None:
    path = tmp_path / "answer.json"
    path.write_text(json.dumps({"outcome": "y", "exposure": "x", "estimate": -0.4}))
    loaded = load_answer(path)
    assert loaded is not None
    assert loaded.sign == "negative"
    assert loaded.status == "tested"


@pytest.mark.parametrize(
    "body",
    [
        {"estimate": 0.4, "sign": "negative"},
        {"ci_low": 1.0},
        {"ci_low": 2.0, "ci_high": 1.0},
        {"p": 1.5},
        {"unknown_field": 1},
        {"status": "done"},
    ],
)
def test_a_broken_answer_is_not_loaded(tmp_path: Path, body: dict) -> None:
    path = tmp_path / "answer.json"
    path.write_text(json.dumps(body))
    assert load_answer(path) is None


def test_missing_and_non_json_files_are_not_loaded(tmp_path: Path) -> None:
    assert load_answer(tmp_path / "absent.json") is None
    bad = tmp_path / "bad.json"
    bad.write_text("not json")
    assert load_answer(bad) is None


def test_a_valid_answer_is_loaded(tmp_path: Path) -> None:
    path = tmp_path / "answer.json"
    path.write_text(Answer(outcome="y", exposure="x", estimate=1.0, p=0.01).model_dump_json())
    assert load_answer(path) == Answer(
        outcome="y", exposure="x", estimate=1.0, p=0.01, sign="positive"
    )
