from management.explore.paper_answers import cited_sentences, grounded_markdown, support
from management.papers.citations import normalize_citations


def test_cited_sentence_filter_keeps_decimal_and_post_punctuation_citations():
    assert cited_sentences("Accuracy is 78.4. [1] An unsupported claim. Another finding [2].") == [
        "Accuracy is 78.4. [1]",
        "Another finding [2].",
    ]


def test_support_is_a_lexical_indicator():
    assert support("accuracy score 78", "The accuracy score was 78") == "strong"
    assert support("unrelated topic", "The accuracy score was 78") == "weak"


def test_grounded_markdown_retains_table_structure_and_removes_uncited_rows():
    source = (
        "A cited introduction [1]. An unsupported claim.\n\n"
        "| Claim [1] | Evidence [1] |\n"
        "|---|---|\n"
        "| Retrieved paper excerpt [1] | Attention is used by the Transformer. [1] |\n"
        "| Unsupported value | 123 [9] |\n\n"
        "Another cited finding [1]."
    )
    normalized, _ = normalize_citations(source, 1)
    text, supported = grounded_markdown(normalized)
    assert text == (
        "A cited introduction [1].\n\n"
        "| Claim [1] | Evidence [1] |\n"
        "|---|---|\n"
        "| Retrieved paper excerpt [1] | Attention is used by the Transformer. [1] |\n\n"
        "Another cited finding [1]."
    )
    assert len(supported) == 3


def test_table_header_citation_does_not_justify_uncited_body():
    text, supported = grounded_markdown("| Result [1] | Value |\n|---|---|\n| Claim | 100 |")
    assert text == "" and supported == []


def test_prose_keeps_a_citation_on_the_following_line():
    text, supported = grounded_markdown("First claim.\n[1]\n\nSecond claim [2].")
    assert text == "First claim.\n[1]\n\nSecond claim [2]."
    assert supported == ["First claim.\n[1]", "Second claim [2]."]
