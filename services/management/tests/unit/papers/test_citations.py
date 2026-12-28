from management.papers.citations import normalize_citations


def test_groups_ranges_and_first_use_order():
    answer, citations = normalize_citations("A [1, 6], B [2]–[4], C [1-2].", 6)
    assert answer == "A [1][6], B [2][3][4], C [1][2]."
    assert citations == [1, 6, 2, 3, 4]
