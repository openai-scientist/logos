"""The reviewers' points that stand as limits of the package (I16: a point said the untuned fork
had no result after it had run again, and the last review's points all stood)."""

from logos_execution.contents import Work, review_limits


def _work(answers):
    reviews = [
        {"state": "done", "seq": 220, "points": [
            {"id": "220.1", "on": "H1", "text": "units", "evidence": []},
            {"id": "220.2", "on": "H2", "text": "code", "evidence": []},
        ]},
        {"state": "done", "seq": 456, "points": [
            {"id": "456.1", "on": "H2", "text": "fork has no result", "evidence": []},
            {"id": "456.2", "on": "H2", "text": "D2 differs", "evidence": []},
        ]},
    ]  # fmt: skip
    return Work(protocols={}, members={}, runs={}, readings=[], reviews=reviews, answers=answers)


def test_a_point_the_researcher_answered_stands_no_longer_even_in_the_last_review():
    answers = [
        {"point": "220.1", "by": "analysis", "ref": 296},
        {"point": "456.1", "by": "researcher", "ref": 470},
    ]
    said = [x["text"] for x in review_limits(_work(answers))]
    # an earlier point an analysis took up goes; the last review's stand unless answered
    assert said == ["code", "D2 differs"]
    # an analysis does not take up a point of the last review
    answers.append({"point": "456.2", "by": "analysis", "ref": 480})
    assert [x["text"] for x in review_limits(_work(answers))] == ["code", "D2 differs"]
