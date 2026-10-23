"""The hypothesis examples the tests feed the engine stay generic: no mock constraints or budget."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
FIXTURES = ROOT / "tests" / "fixtures"
HYPOTHESES = [FIXTURES / "hypotheses.example.md", FIXTURES / "hypotheses.ml.example.md"]


def test_hypothesis_examples_have_two_hypotheses():
    for path in HYPOTHESES:
        text = path.read_text(encoding="utf-8")
        assert len(re.findall(r"^## H\d+: ", text, flags=re.M)) >= 2, path.name


def test_hypothesis_examples_have_no_mock_constraints_or_budget():
    for path in HYPOTHESES:
        text = path.read_text(encoding="utf-8")
        assert not re.search(r"^## (Constraints|Budget)\b", text, flags=re.M), path.name
