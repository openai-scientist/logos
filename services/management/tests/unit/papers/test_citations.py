from management.papers.citations import normalize_citations


def test_groups_ranges_and_first_use_order():
    answer, citations = normalize_citations("A [1, 6], B [2]–[4], C [1-2].", 6)
    assert answer == "A [1][6], B [2][3][4], C [1][2]."
    assert citations == [1, 6, 2, 3, 4]


def test_invalid_and_enormous_references_are_bounded():
    answer, citations = normalize_citations("A [0, 2, 999] B [1-999999999] C [9]", 3)
    assert answer == "A [2] B [1][2][3] C "
    assert citations == [2, 1, 3]


def test_non_citation_brackets_are_preserved():
    assert normalize_citations("[note] [2020] [3-1]", 2) == ("[note]  ", [])
