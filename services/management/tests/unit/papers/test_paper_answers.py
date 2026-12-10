from management.explore.paper_answers import cited_sentences, support


def test_cited_sentence_filter_keeps_decimal_and_post_punctuation_citations():
    assert cited_sentences("Accuracy is 78.4. [1] An unsupported claim. Another finding [2].") == [
        "Accuracy is 78.4. [1]",
        "Another finding [2].",
    ]


def test_support_is_a_lexical_indicator():
    assert support("accuracy score 78", "The accuracy score was 78") == "strong"
    assert support("unrelated topic", "The accuracy score was 78") == "weak"
