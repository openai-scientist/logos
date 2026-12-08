import re

import pytest

from logos_question import SKILLS
from logos_question.phases import PHASES

FILES = sorted(SKILLS.glob("*.md"))


def _front(path):
    head = path.read_text(encoding="utf-8").split("---")[1]
    return dict(re.findall(r"^(\w+):\s*(.+)$", head, re.M))


def test_there_are_skills():
    assert len(FILES) >= 6


@pytest.mark.parametrize("path", FILES, ids=lambda p: p.stem)
def test_a_skill_names_itself_says_when_and_serves_known_phases(path):
    front = _front(path)
    assert front["name"] == path.stem
    assert front["when"].strip()
    assert front["stages"] == "question"
    phases = re.findall(r"\w+", front.get("phases", ""))
    assert set(phases) <= {k for k, _ in PHASES}
