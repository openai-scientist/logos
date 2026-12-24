"""What a person reads of a tool call names no id, code or revision, and is in one language."""

import re
import unicodedata
from pathlib import Path

import management.workspace
from management.workspace import plain

TITLE = re.compile(r'title=\(?\s*"([^"]+)"')
#: placeholders the caller fills with an id, a hash or a code
CODED = re.compile(r"\{(\w*_ids?|id|design|member|revision|sha256|key|field|kind|status|part)\}")


def test_no_tool_title_shows_a_code_or_another_language():
    root = Path(management.workspace.__file__).parent
    titles = [t for p in root.rglob("*.py") for t in TITLE.findall(p.read_text("utf-8"))]
    assert len(titles) > 100
    assert [t for t in titles if CODED.search(t) or not t.isascii()] == []


#: names stored before the core was English only: ``objects`` still reads them
STORED = {"objects.py", "plain.py"}


def test_the_code_holds_english_only():
    """Letters only Vietnamese has. A second language is designed apart, never mixed in."""
    root = Path(management.workspace.__file__).parents[1]
    seen = re.compile("[\u0111\u031b\u0309\u0323]")  # d with stroke, horn, hook above, dot below
    texts = {p.name: p.read_text("utf-8") for p in root.rglob("*.py") if p.name not in STORED}
    assert [n for n, text in texts.items() if seen.search(unicodedata.normalize("NFD", text))] == []


def test_what_a_workspace_hands_on_has_a_name_a_person_knows():
    """100 of 143 pins of the recorded runs read "now uses: handed" or "external"."""
    said = {k: plain.name(k) for k in ("question.handed", "design.handed", "external")}
    assert set(said.values()) == {"approved question", "locked study plan", "outside source"}
