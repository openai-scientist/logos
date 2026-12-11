"""The question protocol has no "I do not know" string: a researcher who does not know says so in
their own words (Other), and the agent applies its recommended option. Nothing in the agent core
or in management holds the old string or its constant."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PLACES = ("packages/agent", "services/management/src", "services/management/tests")
#: built from pieces, so this file does not hold what it looks for
OLD = ("Tôi không " + "biết", "DONT_" + "KNOW")


def test_no_file_of_the_agent_or_management_holds_the_old_answer():
    found = [
        f"{path.relative_to(ROOT)}: {word}"
        for place in PLACES
        for path in (ROOT / place).rglob("*.py")
        for word in OLD
        if word in path.read_text(encoding="utf-8", errors="replace")
    ]
    assert found == []
