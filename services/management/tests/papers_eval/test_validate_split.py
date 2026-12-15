import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "papers_eval_split", Path(__file__).with_name("validate_split.py")
)
split = importlib.util.module_from_spec(spec)
spec.loader.exec_module(split)


def test_rejects_overlapping_paper_groups_and_translation_families():
    cases = [
        {"id": "dev", "split": "development", "group": "paper", "family": "question"},
        {"id": "blind", "split": "blind", "group": "paper", "family": "question"},
    ]
    problems = split.errors(cases)
    assert any("group crosses" in problem for problem in problems)
    assert any("family crosses" in problem for problem in problems)
    assert any("expected 60" in problem for problem in problems)
