"""A record written in another language: its words are put into English once, its names, sources
and bytes stay, and nothing is asked of a record that is in English already."""

from logos_writing.in_english import (
    EnglishText,
    EnglishTexts,
    as_english,
    foreign,
    problems_of,
    put_in_english,
)

ASKED = "Thêm previous và pdays có cho AUC cao hơn 0.02 không?"
RECORD = {
    "question": ASKED,
    "title": "A plain title",
    "treatment_id": "rừng ngẫu nhiên",
    "levels": ["Sài_Gòn"],
    "provenance": {"note": "Dữ liệu của trường"},
    "references": [{"citation": "Nguyễn An. Về mô hình."}],
}


def answer(*texts):
    return EnglishTexts(texts=[EnglishText(n=n, english=t) for n, t in enumerate(texts, 1)])


def test_only_the_prose_of_the_study_is_read_as_foreign():
    assert foreign(RECORD, RECORD, None) == [ASKED]


def test_the_english_keeps_the_numbers_and_the_names():
    good = "Does adding previous and pdays raise the AUC by more than 0.02?"
    assert problems_of(answer(good), [ASKED]) == []
    assert "0.02" in problems_of(answer("Does adding them raise the AUC?"), [ASKED])[0]
    assert problems_of(answer(), [ASKED]) == ["give text 1 once"]


def test_the_record_reads_in_english_and_its_names_and_sources_stay():
    def ask(ctx, name, **call):
        assert call["task"]["texts"] == [{"n": 1, "text": ASKED}]
        return answer("Does it raise the AUC by 0.02?"), []

    texts = put_in_english(ask, None, foreign(RECORD))
    assert texts == [{"original": ASKED, "english": "Does it raise the AUC by 0.02?"}]
    read = as_english(RECORD, {t["original"]: t["english"] for t in texts})
    assert read == {**RECORD, "question": "Does it raise the AUC by 0.02?"}


def test_a_record_in_english_asks_nothing():
    assert put_in_english(None, None, foreign({"question": "Does it help?"})) == []
