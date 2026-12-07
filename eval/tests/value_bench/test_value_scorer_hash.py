"""The decision rule is part of the scorer's hash: a changed rule is a changed scorer."""

from __future__ import annotations

import shutil

from logos_eval.value_bench import run


def test_the_scorer_hash_changes_when_the_decision_rule_changes(tmp_path, monkeypatch):
    for name in run.SCORER:
        shutil.copy(run.HERE / name, tmp_path / name)
    monkeypatch.setattr(run, "HERE", tmp_path)
    before = run.files_hash(run.SCORER)
    rule = tmp_path / "decide.py"
    rule.write_text(rule.read_text(encoding="utf-8") + "\n# changed\n", encoding="utf-8")
    assert run.files_hash(run.SCORER) != before
