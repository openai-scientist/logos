"""The sentences code writes into the sections a stage publishes, in English and Vietnamese."""

TEMPLATES: dict[str, tuple[str, str]] = {
    "know_no_question_map": (
        "the dataset stage recorded no question map",
        "giai đoạn dữ liệu không ghi bản đồ câu hỏi",
    ),
    "know_no_pair_fitness": (
        "the snapshot holds no fitness of a pair",
        "bản chụp dữ liệu không có mức phù hợp của cặp biến nào",
    ),
    "know_no_timeline": (
        "the snapshot places no column in time",
        "bản chụp dữ liệu không xếp cột nào lên trục thời gian",
    ),
    "know_no_check_summary": (
        "no summary of the data checks was recorded, so an empty list of findings does not say "
        "that the checks found nothing",
        "không có bản tóm tắt các kiểm tra dữ liệu, nên danh sách phát hiện trống không có nghĩa "
        "là các kiểm tra không thấy gì",
    ),
    "know_no_hypothesis_set": (
        "the run received no hypothesis set from the hypothesis stage",
        "lần chạy không nhận tập giả thuyết từ giai đoạn giả thuyết",
    ),
    "know_no_literature": (
        "the run received no literature base from the hypothesis stage",
        "lần chạy không nhận cơ sở tài liệu từ giai đoạn giả thuyết",
    ),
    "know_no_pair_cell": (
        "the evidence map has no cell for the pairs this plan tests",
        "bản đồ bằng chứng không có ô nào cho các cặp biến mà kế hoạch này kiểm định",
    ),
    "know_no_pair_studies": (
        "no direct and no related study of {pair} reached the package; search record: {record}",
        "không có nghiên cứu trực tiếp hay liên quan nào về {pair} đến được gói kết quả; "
        "hồ sơ tìm kiếm: {record}",
    ),
    "know_search_capped": ("the search was capped", "lượt tìm kiếm bị giới hạn"),
    "know_search_unscreened": (
        "{n} records returned were never screened",
        "{n} bản ghi tìm được chưa được sàng lọc",
    ),
    "know_search_sources": ("{n} sources answered", "{n} nguồn đã trả lời"),
    "know_no_search_record": ("the cell holds no search record", "ô không có hồ sơ tìm kiếm"),
    "know_no_syntheses": (
        "the literature base holds no decision on pooling the effects of a cell",
        "cơ sở tài liệu không có quyết định gộp hiệu ứng nào của một ô",
    ),
    "know_no_research_ideas": (
        "the hypothesis set holds no idea for a next study",
        "tập giả thuyết không có ý tưởng nào cho nghiên cứu tiếp theo",
    ),
    "know_cards_unread": (
        "the evidence map names cards the run could not read ({ids}); the study count of their "
        "cell includes them and its studies do not",
        "bản đồ bằng chứng nêu các card mà lần chạy không đọc được ({ids}); số nghiên cứu của ô "
        "đó có tính chúng còn danh sách nghiên cứu thì không",
    ),
}


def say(key: str, language: str = "en", **slots: object) -> str:
    """The text of the sentence ``key`` in ``language`` (``vi``, else English) with ``slots``."""
    english, vietnamese = TEMPLATES[key]
    return (vietnamese if language == "vi" else english).format(**slots)
