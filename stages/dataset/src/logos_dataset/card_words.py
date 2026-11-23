"""The fixed words of the data card in the researcher's language.

The card is written in English by code. For a researcher who reads Vietnamese the headings of its
sections, the labels that open its lines and the fixed notes are put in Vietnamese where code
wrote them: a heading as a whole line, a label at the start of a line. A sentence a stage wrote
from the data, a quote of the documents and the student's own words stay as written, and so do
the names of columns and every number."""

from __future__ import annotations

import re

from logos_contract.language import DEFAULT_LANGUAGE

from logos_dataset import record

_HEADINGS_VI = {
    "What to know first": "Điều cần biết trước",
    "What you asked the card to state": "Điều bạn yêu cầu thẻ nêu",
    "The question and the verdict": "Câu hỏi và kết luận",
    "What the data can carry, pair by pair": "Dữ liệu có thể trả lời đến đâu, theo từng cặp",
    "Rows from the file to the analysis": "Số dòng từ tệp đến phân tích",
    "Missing answers by variable of the question": "Ô trống theo từng biến của câu hỏi",
    "Cleaning": "Làm sạch",
    "Limits of the table": "Giới hạn của bảng",
    "Values code changed by itself": "Giá trị mà mã tự thay đổi",
    "Source attributes": "Thuộc tính của nguồn",
    "Methods (copy into the paper)": "Phương pháp (chép vào bài báo)",
    "Variants of your question": "Các biến thể của câu hỏi",
    "Proposed groups of labels": "Nhóm nhãn được đề xuất",
    "Ordered labels coded as numbers": "Nhãn có thứ tự được mã hóa thành số",
    "Readings you confirmed": "Cách đọc bạn đã xác nhận",
    "What the documentation says of the method": "Tài liệu nói gì về phương pháp",
    "Where the data came from": "Dữ liệu đến từ đâu",
    "Open items": "Việc còn mở",
    "Source and how to cite it": "Nguồn và cách trích dẫn",
    "Audit: who decided what, and what was read": "Kiểm toán: ai quyết định gì và đã đọc gì",
    "Decisions": "Các quyết định",
    "Caveats": "Lưu ý",
    "Appendix: variables": "Phụ lục: các biến",
    "Scale and count variables": "Biến thang đo và biến đếm",
    "Scale variables": "Biến thang đo",
}
_ORIGIN_VI = {
    "Created by": "Người tạo ra dữ liệu",
    "When it was collected": "Thu thập khi nào",
    "Where it was collected": "Thu thập ở đâu",
    "How the rows were collected": "Các dòng được thu thập thế nào",
    "How the people were sampled": "Cách chọn người tham gia",
    "What one row is": "Một dòng là gì",
    "Consent of the people": "Sự đồng ý của người tham gia",
    "Licence": "Giấy phép",
    "How to cite it": "Cách trích dẫn",
    "Where it can be found": "Tìm thấy ở đâu",
    "Persistent identifier (DOI)": "Mã định danh cố định (DOI)",
    "Release of the data that was used": "Phiên bản dữ liệu đã dùng",
    "Kind of data": "Loại dữ liệu",
    "Where the data can be obtained": "Lấy dữ liệu ở đâu",
    "Ethics approval or consent basis": "Phê duyệt đạo đức hoặc cơ sở đồng ý",
    "How each group of columns was measured": "Từng nhóm cột được đo thế nào",
    "Over what period they were measured": "Đo trong khoảng thời gian nào",
}
_LABELS_VI = {
    "Question": "Câu hỏi",
    "Verdict": "Kết luận",
    "Strongest claim the data can carry": "Khẳng định mạnh nhất dữ liệu có thể mang",
    "Rows in the file": "Số dòng trong tệp",
    "Rows after cleaning": "Số dòng sau khi làm sạch",
    "Rows with an answer on every column of the question": (
        "Số dòng có câu trả lời ở mọi cột của câu hỏi"
    ),
    "Rows that answered the outcome": "Số dòng có giá trị kết quả",
    "File": "Tệp",
    "Codebook": "Sổ mã",
    "How to cite": "Cách trích dẫn",
    "Rows": "Số dòng",
    "Split": "Chia dữ liệu",
    "Measurement": "Cách đo",
    "Design": "Thiết kế",
    "Sampling": "Chọn mẫu",
    "Larger set": "Nhóm lớn hơn",
    "Sample represents the larger set": "Mẫu đại diện cho nhóm lớn hơn",
    **_ORIGIN_VI,
    **{
        f"{words.capitalize()}, of all rows": f"{vi}, trên tất cả các dòng"
        for words, vi in (
            ("exploration part", "Phần khám phá"),
            ("confirmation part", "Phần xác nhận"),
            ("reserve part", "Phần dự trữ"),
        )
    },
}
_PHRASES_VI = {
    record.NOT_STATED: "bạn chưa nêu",
    "(a proposal, not confirmed by you; ": "(chỉ là đề xuất, bạn chưa xác nhận; ",
    "the documentation states it": "tài liệu có nêu",
    "the documentation says: ": "tài liệu viết: ",
    "from the record of the source": "theo hồ sơ của nguồn",
    "code reads an upload as your own data; say so, or correct it": (
        "mã coi tệp tải lên là dữ liệu của chính bạn; hãy xác nhận hoặc sửa"
    ),
    "(the plan gave ": "(kế hoạch là ",
    ": each row is drawn on its own, so a part holds about its share, not exactly)": (
        ": mỗi dòng được bốc riêng, nên mỗi phần chỉ có số dòng xấp xỉ tỷ lệ của nó)"
    ),
    "the documents say nothing.": "tài liệu không nói gì.",
    "(your words, request ": "(lời của bạn, yêu cầu ",
}


def _anchored() -> list[tuple[re.Pattern[str], str]]:
    found = [
        (re.compile(rf"^## {re.escape(e)}$", re.M), f"## {vi}") for e, vi in _HEADINGS_VI.items()
    ]
    labels = {**_LABELS_VI, "Limit": "Giới hạn", "Note": "Ghi chú"}
    found += [(re.compile(rf"^- {re.escape(e)}: ", re.M), f"- {vi}: ") for e, vi in labels.items()]
    return found


_ANCHORED = _anchored()


def in_language(text: str, language: str) -> str:
    """``text`` with the fixed words of the card in ``language``; unchanged for English or a
    language with no words."""
    if language == DEFAULT_LANGUAGE or language != "vi":
        return text  # only Vietnamese has words so far
    for pattern, said in _ANCHORED:
        text = pattern.sub(lambda _m, said=said: said, text)
    for source, shown in sorted(_PHRASES_VI.items(), key=lambda kv: -len(kv[0])):
        text = text.replace(source, shown)
    return text
