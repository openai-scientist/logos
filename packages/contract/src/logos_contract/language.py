"""The languages a researcher can read LOGOS in, and what a rewording must keep (S1).

The Platform and every engine read these: a project's ``general.language``, the run request's
``language``, the words at a gate and a translated document. A rewording into another language
says the same thing only when it holds the same numbers, as many times each, with the same
decimal point; a document must also keep every name in backticks and every name written as code
writes one (an underscore or an inner capital, ``RemoteWork``).
"""

import re
import unicodedata
from collections import Counter
from typing import Literal

Language = Literal["en", "vi"]
DEFAULT_LANGUAGE: Language = "en"
#: The name of each language as a prompt writes it.
NAMES: dict[str, str] = {"en": "English", "vi": "Vietnamese"}

#: A digit right after a letter belongs to a name ("C1", "H2"), not to a number.
_NUMBER = re.compile(r"\b\d+(?:[.,]\d+)*")
_CODE = re.compile(r"`[^`\n]+`")
_NAME = re.compile(r"\b(?=\w*(?:_|[a-z][A-Z]|[^\W\d_]\d))\w{2,}\b")


#: Letters only Vietnamese has, among the languages written in Latin letters here.
_VI_ONLY = frozenset("ăâđêôơư")
#: The tone marks of Vietnamese: grave, hook above, tilde, acute, dot below.
_TONES = frozenset("̣̀̉̃́")
_MIN_LETTERS = 12
_MIN_VI_LETTERS = 2
#: Marks no other language written in Latin letters here uses (breve, horn, hook above, dot
#: below): French or Spanish accents alone never make a text Vietnamese.
_VI_ONLY_MARKS = frozenset("̛̣̆̉")


def detect_language(text: str) -> Language | None:
    """The language ``text`` is written in: ``vi`` when it carries at least two Vietnamese
    letters (one only Vietnamese has, or a vowel with a tone mark), at least one of them a mark or
    letter no other language here uses; ``en`` for plain ASCII with enough letters to tell; None
    when the text is empty, too short or in neither."""
    text = unicodedata.normalize("NFC", text.lower())
    vi = only = 0
    for c in text:
        marks = set(unicodedata.normalize("NFD", c)[1:])
        vi += c in _VI_ONLY or bool(marks & _TONES)
        only += c == "đ" or bool(marks & _VI_ONLY_MARKS)
    if vi >= _MIN_VI_LETTERS and only:
        return "vi"
    letters = [c for c in text if c.isalpha()]
    if len(letters) >= _MIN_LETTERS and all(c.isascii() for c in letters):
        return "en"
    return None


def numbers(*texts: str) -> Counter[str]:
    """Every number of ``texts``, as written, with how often it appears. A name such as ``C1``
    holds no number: a question may say what it names instead."""
    return Counter(n.rstrip(".,") for text in texts for n in _NUMBER.findall(text))


def facts(*texts: str) -> Counter[str]:
    """What a translated document keeps: its numbers, its names in backticks and its names as
    code writes them."""
    found = numbers(*texts)
    for text in texts:
        found.update(_CODE.findall(text))
        found.update(_NAME.findall(_CODE.sub(" ", text)))
    return found


def difference(before: Counter[str], after: Counter[str]) -> tuple[list[str], list[str]]:
    """What a rewording lost and what it added; two empty lists when it kept everything."""
    return sorted((before - after).elements()), sorted((after - before).elements())


_RULE = """\
Language. The researcher reads {name}. Their problem, answers and \
notes may be in {name}: read them as they are.
- Write in natural {name} everything the researcher will read: the questions you ask and their \
options, proposals, the reasons and notes you give, summaries and the words of a finding.
- Address the researcher in a professional, neutral register: the plain second-person word of \
{name}, never a title, a role (student, learner) or a family or age-based word. Say what a thing \
means for their study. Never show the name of a tool, a field, a status or an internal id: say \
"it fits, with limits", not fit_with_limits.
- Name the role of a variable in the words of the researcher's own field, not of epidemiology: an \
"exposure" is the factor the study looks at, an "outcome" what it explains.
- Keep exact every number, the names of the columns as the data writes them, citations and the \
names of licences.
- Keep in English what the code reads back: an argument that is a name, a key, an id or a choice \
from a list, the search terms for the literature, and every field a later stage computes with.
- A manuscript is written in English, to the journal's standard."""


def language_rule(language: str) -> str | None:
    """The rule to add to an agent's system prompt in ``language``; None for the default."""
    if language == DEFAULT_LANGUAGE or language not in NAMES:
        return None
    return _RULE.format(name=NAMES[language])


_CODE_NAMES = (
    "Keep in English everything the code reads back: variable names, new column names and the "
    "output variable name. Keep column names as the data writes them and every number exact."
)


def code_language_rule(language: str) -> str:
    """The language rule for an agent that writes code: names stay English, prose follows
    ``language``."""
    if language == DEFAULT_LANGUAGE or language not in NAMES:
        return _CODE_NAMES
    return (
        f"{_CODE_NAMES} Write `display_instruction` and every text meant for the researcher in "
        f"natural {NAMES[language]}."
    )
