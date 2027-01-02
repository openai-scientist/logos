"""What the package tells of the literature: the words searched with and what each paper found."""

from logos_execution import contents


def test_the_package_gives_the_words_of_every_search_and_what_each_paper_found():
    finding = {"card": "c1", "claim": "Renovated flats let for more.", "effect": "4%",
               "answers": ["closest", "size"]}  # fmt: skip
    evidence = {
        "protocol": {"queries": []},
        "searches": [{"queries": ["renovation rent"]}, {"queries": ["hedonic", "renovation rent"]}],
        "cards": [{"id": "c1", "title": "Rent", "included": True}],
        "matrix": {"findings": [finding | {"id": "f1"}], "expected": {
            "unit": "euro", "low": 20.0, "high": 60.0, "trust": "fair", "why": "one city",
            "against_what_matters": "around it", "left_out": [],
            "from": [{"finding": "f1", "study": "Rent", "low": 20.0, "high": 60.0,
                      "low_from": "0.02*1000", "high_from": "0.06*1000", "how": "of the mean"}]}},
    }  # fmt: skip
    sources = contents.Sources(question={"question": {"id": "q"}, "evidence": evidence})
    told = contents.question_section(sources, contents._reader(sources))
    assert told["search"]["queries"] == ["renovation rent", "hedonic"]
    (paper,) = told["papers"]
    assert paper["found"] == [
        {"claim": "Renovated flats let for more.", "effect": "4%", "answers": ["closest", "size"]}
    ]
    # the size to expect names the paper it comes from as the package does
    assert told["expected_size"]["from"] == [
        {"paper": "paper 1", "low": 20.0, "high": 60.0, "how": "of the mean"}
    ]
