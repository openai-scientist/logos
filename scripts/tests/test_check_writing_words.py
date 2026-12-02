"""The check of word lists in the writing code finds a pattern of word alternatives and a
collection of words, leaves ids and marks alone, and holds the code to the lists on file."""

import check_writing_words as check


def names(source: str) -> list[str]:
    return [name for _, name, _ in check.lists_of(source)]


def test_a_pattern_of_word_alternatives_is_found_wherever_it_is_written():
    source = (
        "import re\n"
        'CLAIM = re.compile(r"\\b(?:improve|increase|reduce)s?\\b", re.I)\n'
        "def tells(text):\n"
        '    return re.search(r"\\b(?:Tables?|Figures?|Supplementary)\\s", text)\n'
    )
    assert names(source) == ["CLAIM", "tells"]


def test_a_collection_of_words_at_the_top_of_a_module_is_found():
    assert names('COMMON = {"the", "and", "with"}\n') == ["COMMON"]
    assert names('WORDS = {"a": "the adjustment set", "b": "the model family", "c": "x y"}\n') == [
        "WORDS"
    ]


def test_ids_marks_and_short_keys_are_not_lists_of_words():
    source = (
        "import re\n"
        'END = re.compile(r"\\.(ci|lo|hi)$")\n'
        'KIND = re.compile(r"(?:fig|tab):")\n'
        'KEYS = ("adjustment_set", "rows_kept", "exposure_form")\n'
        'PAIR = ("data", "methods")\n'
    )
    assert names(source) == []


def test_a_list_that_changes_gets_another_mark():
    one = check.lists_of('WORDS = ("show", "prove", "reveal")\n')
    two = check.lists_of('WORDS = ("show", "prove", "reveal", "confirm")\n')
    assert one[0][2] != two[0][2]


def test_a_new_list_and_a_line_whose_list_is_gone_are_both_problems():
    found = {"style.py:CLAIM:aaaa": 3, "paper.py:tells:bbbb": 9}
    assert check.problems(found, ["style.py:CLAIM:aaaa", "paper.py:tells:bbbb"]) == []
    new = check.problems(found, ["style.py:CLAIM:aaaa"])
    assert len(new) == 1 and "paper.py:9" in new[0] and new[0].startswith("problem: ")
    gone = check.problems({"style.py:CLAIM:aaaa": 3}, ["style.py:CLAIM:aaaa", "gone.py:X:cccc"])
    assert len(gone) == 1 and "no longer in the code" in gone[0]


def test_the_writing_code_holds_no_list_that_is_not_on_file():
    assert check.main([]) == 0
