"""The words of the data card in the researcher's language.

The card is written in English by code. For a researcher who reads Vietnamese every text code
writes is put in Vietnamese through the catalog of the harness (``add_templates``): the headings,
the labels that open a line, the fixed notes and the sentences made from the data (the limits, the
findings, the audit, the Methods paragraph). Each template is the English text a function writes
with its ``{name}`` slots, and the same text in Vietnamese; the slots hold a column name, a number,
an id or the student's own words, and none of them is translated. A quote of the documents stays
as written too. ``finding_words`` holds the sentences of the analysis."""

from __future__ import annotations

from logos_contract.language import DEFAULT_LANGUAGE
from logos_contract.words import AXIS_LABELS, VERDICT_WORDS
from logos_engine.i18n import CATALOGS, add_templates

from logos_dataset import finding_words, record
from logos_dataset.card import (
    _ATTRIBUTES,
    IMPORTED_AWAY_CAVEAT,
    LEGEND,
    QUERY_SELECTION_CAVEAT,
    SCALE_EXTREMES_CAVEAT,
    SOURCE_MARKS,
)
from logos_dataset.card import _COLUMNS as _VARIABLE_COLUMNS
from logos_dataset.finding_words import Templates, with_some
from logos_dataset.workspace import (
    ZEROS_NOT_KNOWN,
    ZEROS_RAISED,
    ZEROS_SUSPECTED,
    ZEROS_UNASSESSED,
)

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
    "What was computed for the next stages": "Những gì đã tính cho các bước sau",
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
_LINE_LABELS_VI = {
    "Rows of the population the question is about": "Số dòng của nhóm mà câu hỏi nói đến",
    "Rows of that population with an answer on every column of the question": (
        "Số dòng của nhóm đó có câu trả lời ở mọi cột của câu hỏi"
    ),
    "File SHA-256": "SHA-256 của tệp",
    "Cleaned table hash": "Mã băm của bảng đã làm sạch",
    "Split mask hash": "Mã băm của mặt nạ chia dữ liệu",
    "Software": "Phần mềm",
    "Member": "Thành viên trong tệp nén",
    "Sheet": "Trang tính",
    "Survey design": "Thiết kế khảo sát",
    "Limit": "Giới hạn",
    "Note": "Ghi chú",
}
_ATTRIBUTES_VI = {
    "measurement": "Cách đo",
    "design": "Thiết kế",
    "sampling": "Chọn mẫu",
    "larger_set": "Nhóm lớn hơn",
    "represents": "Mẫu đại diện cho nhóm lớn hơn",
}
_AXES_VI = {
    "timing": "Thứ tự thời gian",
    "measurement": "Cách đo",
    "sample_strength": "Đủ dòng",
    "missing": "Câu trả lời thiếu",
    "positivity": "Tương phản giữa các nhóm",
    "cluster": "Đơn vị lặp lại",
    "generalisation": "Áp dụng cho ai",
}
_VERDICTS_VI = {
    "fit": "phù hợp với câu hỏi",
    "fit_with_limits": "dùng được, có giới hạn",
    "not_fit": "không phù hợp với câu hỏi",
}
_CEILINGS_VI = {
    "descriptive": "mô tả những gì dữ liệu cho thấy; không thể khẳng định mối liên quan",
    "association": "báo cáo một mối liên quan; không thể khẳng định nguyên nhân",
    "causal": "một khẳng định nhân quả còn mở, nếu thiết kế cho phép",
}
_STATUS_VI = {"ok": "ổn", "limited": "hạn chế", "unknown": "chưa biết"}
_CEILING_CELLS_VI = {"descriptive": "mô tả", "association": "liên quan", "causal": "nhân quả"}
_STEPS_VI = {
    "set_invalid_missing": "các giá trị vi phạm một quy tắc bạn đã xác nhận được đặt thành giá "
    "trị thiếu",
    "set_missing_codes": "các mã {codes} được đọc là giá trị thiếu",
    "normalise_text": "chính tả và khoảng trắng được chỉnh cho gọn",
    "cast": "kiểu dữ liệu được đổi thành {type}",
    "keep_word_as_level": "từ {codes} được giữ lại như một câu trả lời",
    "drop_duplicate_rows": "các dòng giống nhau ở mọi cột bị loại bỏ",
}
_ATTRIBUTE_WORDS_VI = {
    "self_report": "câu trả lời tự báo cáo",
    "instrument": "một công cụ hoặc bài kiểm tra",
    "administrative": "hồ sơ được lưu cho mục đích khác",
    "cross_section": "một thời điểm",
    "panel": "cùng các đơn vị được theo dõi theo thời gian",
    "repeated_cross_section": "các đơn vị khác nhau ở nhiều thời điểm",
    "probability": "một mẫu ngẫu nhiên từ nhóm lớn hơn",
    "self_selected": "người tham gia tự chọn tham gia",
    "convenience": "những người trong tầm với",
    "census": "mọi đơn vị của nhóm",
    "unknown": "chưa biết",
}
_CAVEATS_VI = {
    SCALE_EXTREMES_CAVEAT: "giá trị nhỏ nhất và lớn nhất hiển thị cho một cột thang đo mỗi giá "
    "trị thuộc về một dòng: khác với các giá trị được liệt kê, chúng vẫn hiển thị dù ít dòng hơn "
    "nhóm nhỏ nhất được báo cáo có chung giá trị đó",
    IMPORTED_AWAY_CAVEAT: "bộ dữ liệu công khai này được nhập khi người nghiên cứu vắng mặt: "
    "người nghiên cứu chưa xác nhận việc nhập",
    QUERY_SELECTION_CAVEAT: "các dòng là kết quả của một truy vấn do người nghiên cứu viết, truy "
    "vấn này chọn ai nằm trong tệp: người nghiên cứu xác nhận rằng truy vấn giữ lại những người "
    "mà câu hỏi nói đến",
}
_ACTORS_VI = {
    "code": "mã",
    "llm": "mô hình",
    "researcher": "người nghiên cứu",
    "data_formulator": "Data Formulator",
}
_READ_VI = {
    "univariate profile of every column": "hồ sơ mô tả của từng cột",
    "data checks and missingness patterns": "các kiểm tra dữ liệu và mẫu hình thiếu dữ liệu",
    "variable descriptions from the data card": "mô tả các biến lấy từ thẻ dữ liệu",
    "complete-case counts of proposed questions": "số dòng đầy đủ của các câu hỏi được đề xuất",
}
_CONFIRMED_KINDS_VI = {
    "na word": "từ chỉ giá trị thiếu của cột ",
    "key meaning": "ý nghĩa của cột khóa ",
    "order coding": "mã hóa thứ tự của cột ",
    "column order": "thứ tự các nhãn của cột ",
    "column time": "thời điểm của cột ",
    "outcome floor": "cách đọc các số 0 của kết quả ",
}


def _cells(table: dict[str, str]) -> Templates:
    """The words that fill a cell of a table, found between its bars."""
    return [(f" {en} |", f" {vi} |") for en, vi in table.items()]


def _structure() -> Templates:
    found: Templates = []
    found += [(f"\n## {e}\n", f"\n## {vi}\n") for e, vi in _HEADINGS_VI.items()]
    labels = {**_LABELS_VI, **_LINE_LABELS_VI}
    found += [(f"\n- {e}: {{v}}", f"\n- {vi}: {{v}}") for e, vi in labels.items()]
    found += [
        ("\n- Question: not mapped yet", "\n- Câu hỏi: chưa được ánh xạ"),
        (
            "\n- Counts below {k_n} are never shown",
            "\n- Các số đếm dưới {k_n} không bao giờ được hiển thị",
        ),
        (
            "\n- Verdict: not computed yet; the question map, split or source attributes wait",
            "\n- Kết luận: chưa tính được; bản đồ câu hỏi, việc chia dữ liệu hoặc thuộc tính của "
            "nguồn đang chờ",
        ),
        ("(accepted by the researcher)", "(người nghiên cứu đã chấp nhận)"),
        ("(not accepted)", "(chưa được chấp nhận)"),
        ("\n- none\n", "\n- không có\n"),
        ("\n- not stated yet\n", "\n- chưa nêu\n"),
        (
            LEGEND,
            "Nguồn của một thuộc tính: ᶠ tệp dữ liệu, ᶜᵇ sổ mã, ᶜ quy tắc trong mã, ᵐ mô hình, "
            "ʳ người nghiên cứu.",
        ),
        (
            f"| {_VARIABLE_COLUMNS} |",
            "| # | Tên | Nhãn | Kiểu | Thang đo | Vai trò | Giá trị | Thiếu | Hợp lệ | Cờ |",
        ),
        (
            "| Name | Valid | Mean | SD | Min | P25 | Median | P75 | Max |",
            "| Tên | Hợp lệ | Trung bình | Độ lệch chuẩn | Nhỏ nhất | P25 | Trung vị | P75 | "
            "Lớn nhất |",
        ),
        ("+{k_n} more", "+{k_n} giá trị nữa"),
        (": withheld empty cells", ": không hiển thị ô trống"),
        ("\n- {c}: {n_n} empty cells", "\n- {c}: {n_n} ô trống"),
        (": withheld", ": không hiển thị"),
        (" withheld |", " không hiển thị |"),
        (" withheld;", " không hiển thị;"),
        (
            "(the plan gave {k_n}: each row is drawn on its own, so a part holds about its share, "
            "not exactly)",
            "(kế hoạch là {k_n}: mỗi dòng được bốc riêng, nên mỗi phần chỉ có số dòng xấp xỉ tỷ "
            "lệ của nó)",
        ),
    ]
    # the pairs of the question
    head_en = ["Pair", "Claim at most", *AXIS_LABELS.values()]
    head_vi = ["Cặp", "Khẳng định tối đa", *(_AXES_VI[a] for a in AXIS_LABELS)]
    found.append(("| " + " | ".join(head_en) + " |", "| " + " | ".join(head_vi) + " |"))
    for axis, en in AXIS_LABELS.items():
        found += [
            (f"\n- {en} (all pairs): ", f"\n- {_AXES_VI[axis]} (tất cả các cặp): "),
            (f"\n- {en} ({{who}}): ", f"\n- {_AXES_VI[axis]} ({{who}}): "),
        ]
    found += _cells({record.STATUS_WORDS[k]: v for k, v in _STATUS_VI.items()})
    found += _cells(_CEILING_CELLS_VI)
    found += [(record.CEILING_WORDS[k], v) for k, v in _CEILINGS_VI.items()]
    found += [(VERDICT_WORDS[k], v) for k, v in _VERDICTS_VI.items()]
    # the cleaning, the open items, the source
    found += [
        ("\n- No value of the file was changed.", "\n- Không có giá trị nào của tệp bị thay đổi."),
        ("the column was changed", "cột đã bị thay đổi"),
        *[(record._STEP_WORDS[k], v) for k, v in _STEPS_VI.items()],
        (
            "\n- {n_n} columns have no known time of recording yet; which of two columns comes "
            "first stays a limit until you confirm it",
            "\n- {n_n} cột chưa biết được ghi nhận lúc nào; cột nào trong hai cột có trước vẫn là "
            "một giới hạn cho đến khi bạn xác nhận",
        ),
        ("\n- {n_n} more are in the data card file", "\n- còn {n_n} mục nữa trong tệp thẻ dữ liệu"),
        (
            "dating: {c}: the documentation names it but states no time for it",
            "xác định thời điểm: {c}: tài liệu có nêu cột này nhưng không nêu thời điểm của nó",
        ),
        (
            "dictionary: {c}: " + record.UNPLACED,
            "từ điển dữ liệu: {c}: chưa biết cột này được ghi nhận lúc nào, nên cũng chưa biết nó "
            "có trước hay sau một cột khác",
        ),
        (
            "source attributes: measurement, design, sampling, the larger set and whether the "
            "sample represents it are the agent's reading; the researcher has not confirmed them",
            "thuộc tính của nguồn: cách đo, thiết kế, cách chọn mẫu, nhóm lớn hơn và việc mẫu có "
            "đại diện cho nó hay không là cách đọc của tác nhân; người nghiên cứu chưa xác nhận",
        ),
        (
            "survey design: {c} may be a {r} of the sample and the researcher has not said; "
            "analyses do not use it",
            "thiết kế khảo sát: {c} có thể là {r} của mẫu và người nghiên cứu chưa nói; các phân "
            "tích không dùng nó",
        ),
        (
            "split: the split of this run was drawn for a table or a question that no longer "
            "stands, so none is published and the later stages have no parts to read",
            "chia dữ liệu: phần chia của lần chạy này được bốc cho một bảng hoặc một câu hỏi "
            "không còn đứng vững, nên không có phần nào được công bố và các bước sau không có "
            "phần để đọc",
        ),
        (
            "source {c}: the licence of this validation source is not recorded",
            "nguồn {c}: giấy phép của nguồn kiểm chứng này chưa được ghi nhận",
        ),
        ("\n- File: {n} ({f}, {b_n} bytes)", "\n- Tệp: {n} ({f}, {b_n} byte)"),
        ("\n- Codebook: none", "\n- Sổ mã: không có"),
        ("\n- Licence: not recorded", "\n- Giấy phép: chưa ghi nhận"),
        (
            "\n- Read through a {k} connection on {w}",
            "\n- Đọc qua một kết nối {k} vào {w}",
        ),
        ("\n- Read through a {k} connection\n", "\n- Đọc qua một kết nối {k}\n"),
        (
            "\n- How to cite: no citation is recorded; take it from the publisher of the file, "
            "and give the SHA-256 above so a reader can check the file",
            "\n- Cách trích dẫn: chưa có trích dẫn nào được ghi nhận; hãy lấy từ nhà xuất bản của "
            "tệp, và nêu SHA-256 ở trên để người đọc kiểm tra được tệp",
        ),
        (
            "\n- How to cite: none; the data were provided by the author",
            "\n- Cách trích dẫn: không có; dữ liệu do tác giả cung cấp",
        ),
        ("\n- Rows: {a_n}; columns: {b_n}", "\n- Số dòng: {a_n}; số cột: {b_n}"),
        (
            "\n- Survey design: none recorded; analyses assume a simple random sample.",
            "\n- Thiết kế khảo sát: chưa ghi nhận; các phân tích giả định một mẫu ngẫu nhiên đơn "
            "giản.",
        ),
        (
            "\n- Survey design: none recorded, and the source is not stated to be a probability "
            "sample: no weights apply and results describe the rows of this table.",
            "\n- Thiết kế khảo sát: chưa ghi nhận, và nguồn không được nêu là một mẫu xác suất: "
            "không áp dụng trọng số và kết quả mô tả các dòng của bảng này.",
        ),
    ]
    # the split of the rows
    for en_part, vi_part in (("{e_n} exploration rows, ", "{e_n} dòng khám phá, "), ("", "")):
        found += [
            (
                f"\n- Split: seed {{s_n}}; {en_part}{{c_n}} confirmation rows; by unit of {{u}}",
                f"\n- Chia dữ liệu: hạt giống {{s_n}}; {vi_part}{{c_n}} dòng xác nhận; theo đơn vị "
                "{u}",
            ),
            (
                f"\n- Split: seed {{s_n}}; {en_part}{{c_n}} confirmation rows\n",
                f"\n- Chia dữ liệu: hạt giống {{s_n}}; {vi_part}{{c_n}} dòng xác nhận\n",
            ),
        ]
    return found


def _source_of_the_data() -> Templates:
    return [
        ("; stands for that group: yes\n", "; đại diện cho nhóm đó: có\n"),
        ("; stands for that group: no\n", "; đại diện cho nhóm đó: không\n"),
        ("; stands for that group: {w}", "; đại diện cho nhóm đó: {w}"),
        ("; drawn from {l}", "; lấy từ {l}"),
        ("the other columns: {w}", "các cột còn lại: {w}"),
        ("each row is identified by {c}: {m}", "mỗi dòng được xác định bởi {c}: {m}"),
        (record.NOT_STATED, "bạn chưa nêu"),
        (record.NONE_BY_NATURE["own_unpublished"], "không có: dữ liệu riêng chưa công bố"),
        (
            record.NONE_BY_NATURE["third_party_unpublished"],
            "không có: dữ liệu chưa công bố do bên thứ ba giữ",
        ),
        (
            "(a proposal, not confirmed by you; code reads an upload as your own data; say so, or "
            "correct it)",
            "(chỉ là đề xuất, bạn chưa xác nhận; mã coi tệp tải lên là dữ liệu của chính bạn; hãy "
            "xác nhận hoặc sửa)",
        ),
        (
            "(a proposal, not confirmed by you; from the record of the source)",
            "(chỉ là đề xuất, bạn chưa xác nhận; theo hồ sơ của nguồn)",
        ),
        (
            "(a proposal, not confirmed by you; the documentation states it)",
            "(chỉ là đề xuất, bạn chưa xác nhận; tài liệu có nêu)",
        ),
        (
            "(a proposal, not confirmed by you; the documentation says: “{q}”)",
            "(chỉ là đề xuất, bạn chưa xác nhận; tài liệu viết: “{q}”)",
        ),
    ]


def _audit() -> Templates:
    found: Templates = [
        ("| Decision | Decided by |", "| Quyết định | Do ai quyết định |"),
        ("\n| Meaning of each column | ", "\n| Ý nghĩa của từng cột | "),
        ("\n| How the sample was drawn | ", "\n| Cách chọn mẫu | "),
        ("\n| Survey design | ", "\n| Thiết kế khảo sát | "),
        ("\n| Link of the question to columns | ", "\n| Liên kết của câu hỏi với các cột | "),
        ("\n| Cleaning steps | ", "\n| Các bước làm sạch | "),
        ("\n| Split of the rows | ", "\n| Cách chia các dòng | "),
        ("\n| Pair verdicts and claim ceiling | ", "\n| Kết luận từng cặp và trần khẳng định | "),
        ("\n| Verdict | ", "\n| Kết luận | "),
        (" | not stated yet |", " | chưa nêu |"),
        (" | the researcher (confirmed) |", " | người nghiên cứu (đã xác nhận) |"),
        (
            " | the agent's reading, not confirmed by the researcher |",
            " | cách đọc của tác nhân, người nghiên cứu chưa xác nhận |",
        ),
        (" | the researcher |", " | người nghiên cứu |"),
        (" | none given |", " | chưa nêu |"),
        (" | agent and researcher |", " | tác nhân và người nghiên cứu |"),
        (" | agent |", " | tác nhân |"),
        (" | researcher |", " | người nghiên cứu |"),
        (" | not mapped yet |", " | chưa được ánh xạ |"),
        (
            " | {n_n} step, each answering a finding of code |",
            " | {n_n} bước, mỗi bước trả lời một phát hiện của mã |",
        ),
        (
            " | {n_n} steps, each answering a finding of code |",
            " | {n_n} bước, mỗi bước trả lời một phát hiện của mã |",
        ),
        (" | code |", " | mã |"),
        (" | accepted by the researcher |", " | được người nghiên cứu chấp nhận |"),
        (" | not accepted by anyone |", " | chưa ai chấp nhận |"),
        ("a model {n_n}", "mô hình {n_n}"),
        ("the file {n_n}", "tệp {n_n}"),
        ("the codebook {n_n}", "sổ mã {n_n}"),
        ("the researcher {n_n}", "người nghiên cứu {n_n}"),
        ("code {n_n}", "mã {n_n}"),
        (" | not recorded |", " | chưa ghi nhận |"),
    ]
    for actor, actor_vi in _ACTORS_VI.items():
        found += [
            (f"\n- {actor} saw no rows: ", f"\n- {actor_vi} không xem dòng nào: "),
            (f"\n- {actor} saw all rows: ", f"\n- {actor_vi} đã xem tất cả các dòng: "),
            (
                f"\n- {actor} saw exploration rows: ",
                f"\n- {actor_vi} đã xem các dòng khám phá: ",
            ),
        ]
    found += [(en, vi) for en, vi in _READ_VI.items()]
    found += [
        (
            "check {k} read the values of {o} before the outcome was defined",
            "kiểm tra {k} đã đọc các giá trị của {o} trước khi kết quả được xác định",
        ),
        (
            "({o} by {c}, levels {l}; ratio {r_n})",
            "({o} theo {c}, các mức {l}; tỷ số {r_n})",
        ),
        ("({o} by {c}; ratio {r_n})", "({o} theo {c}; tỷ số {r_n})"),
        (
            "({o} by {c}, levels {l}; power of ten {p})",
            "({o} theo {c}, các mức {l}; lũy thừa của mười {p})",
        ),
        ("({o} by {c}; power of ten {p})", "({o} theo {c}; lũy thừa của mười {p})"),
    ]
    return found


def _attributes() -> Templates:
    found: Templates = []
    # a yes or a no is shorter than the slot, so it comes first and carries its line's end
    for answer, vi in (("yes", "có"), ("no", "không")):
        found += [
            (
                "\n- Sample represents the larger set: not confirmed by the researcher; the agent "
                f"read it as {answer}\n",
                "\n- Mẫu đại diện cho nhóm lớn hơn: người nghiên cứu chưa xác nhận; tác nhân đọc "
                f"nó là {vi}\n",
            ),
            (
                f"\n- Sample represents the larger set: {answer} (confirmed by the researcher)\n",
                f"\n- Mẫu đại diện cho nhóm lớn hơn: {vi} (người nghiên cứu đã xác nhận)\n",
            ),
        ]
    for key, en in _ATTRIBUTES:
        vi = _ATTRIBUTES_VI[key]
        found += [
            (
                f"\n- {en}: {{w}} (confirmed by the researcher)",
                f"\n- {vi}: {{w}} (người nghiên cứu đã xác nhận)",
            ),
            (
                f"\n- {en}: not confirmed by the researcher; the agent read it as {{w}}",
                f"\n- {vi}: người nghiên cứu chưa xác nhận; tác nhân đọc nó là {{w}}",
            ),
        ]
    found += [(record._CODE_ATTRIBUTES[k], v) for k, v in _ATTRIBUTE_WORDS_VI.items()]
    found += [
        (SCALE_EXTREMES_CAVEAT, _CAVEATS_VI[SCALE_EXTREMES_CAVEAT]),
        (IMPORTED_AWAY_CAVEAT, _CAVEATS_VI[IMPORTED_AWAY_CAVEAT]),
        (QUERY_SELECTION_CAVEAT, _CAVEATS_VI[QUERY_SELECTION_CAVEAT]),
    ]
    return found


def _methods() -> Templates:
    found: Templates = [
        (
            "The data are {t}, a file of {n_n} rows and {m_n} columns (SHA-256 {h}…).",
            "Dữ liệu là {t}, một tệp gồm {n_n} dòng và {m_n} cột (SHA-256 {h}…).",
        ),
        (
            "The answers are {a}, collected at {d}.",
            "Các câu trả lời là {a}, được thu thập tại {d}.",
        ),
        (
            "Participants chose to take part, so the sample is self-selected and its results "
            "describe these participants, not {l}.",
            "Người tham gia tự chọn tham gia, nên mẫu là mẫu tự chọn và kết quả của nó mô tả những "
            "người tham gia này, không phải {l}.",
        ),
        (
            "Participants were those within reach, so the sample is a convenience sample and its "
            "results describe these participants, not {l}.",
            "Người tham gia là những người trong tầm với, nên mẫu là mẫu thuận tiện và kết quả của "
            "nó mô tả những người tham gia này, không phải {l}.",
        ),
        ("The file holds every unit of {l}.", "Tệp chứa mọi đơn vị của {l}."),
        ("The rows are a random draw from {l}.", "Các dòng là một mẫu ngẫu nhiên rút từ {l}."),
        (
            "How the sample was drawn is not known.",
            "Chưa biết mẫu được chọn như thế nào.",
        ),
        (
            "The researcher has not confirmed this: it is the agent's reading.",
            "Người nghiên cứu chưa xác nhận điều này: đây là cách đọc của tác nhân.",
        ),
        (
            "The survey design the researcher gave is: {d}.",
            "Thiết kế khảo sát mà người nghiên cứu nêu là: {d}.",
        ),
        (
            "Cleaning changed no value of the file.",
            "Việc làm sạch không thay đổi giá trị nào của tệp.",
        ),
        (
            "Cleaning had {n_n} step and left {k_n} rows.",
            "Việc làm sạch có {n_n} bước và còn lại {k_n} dòng.",
        ),
        (
            "Cleaning had {n_n} steps and left {k_n} rows.",
            "Việc làm sạch có {n_n} bước và còn lại {k_n} dòng.",
        ),
        ("Cleaning had {n_n} step.", "Việc làm sạch có {n_n} bước."),
        ("Cleaning had {n_n} steps.", "Việc làm sạch có {n_n} bước."),
        (
            "{c_n} of the {n_n} rows have an answer on every column of the question.",
            "{c_n} trong {n_n} dòng có câu trả lời ở mọi cột của câu hỏi.",
        ),
        (
            "an undisclosed number of of the {n_n} rows have an answer on every column of the "
            "question.",
            "Một số lượng không công bố trong {n_n} dòng có câu trả lời ở mọi cột của câu hỏi.",
        ),
        (
            "The question is about {a} rows of the table; {b} rows of that population have an "
            "answer on every column of the question.",
            "Câu hỏi nói về {a} dòng của bảng; {b} dòng của nhóm đó có câu trả lời ở mọi cột của "
            "câu hỏi.",
        ),
        (
            "{c_n} rows answered the outcome; a result about it speaks for the people who "
            "answered.",
            "{c_n} dòng đã trả lời kết quả; một kết quả về nó nói cho những người đã trả lời.",
        ),
        (
            "an undisclosed number of rows answered the outcome; a result about it speaks for the "
            "people who answered.",
            "Một số lượng không công bố dòng đã trả lời kết quả; một kết quả về nó nói cho những "
            "người đã trả lời.",
        ),
        (
            "The rows were split once, before any relation between variables was looked at, into "
            "{e_n} exploration and {c_n} confirmation rows (seed {s_n}).",
            "Các dòng được chia một lần, trước khi xem bất kỳ mối quan hệ nào giữa các biến, "
            "thành {e_n} dòng khám phá và {c_n} dòng xác nhận (hạt giống {s_n}).",
        ),
        (
            "{c_n} rows were kept for confirmation (seed {s_n}).",
            "{c_n} dòng được giữ lại để xác nhận (hạt giống {s_n}).",
        ),
        (
            "Whether the data fit the question has not been judged yet.",
            "Chưa đánh giá dữ liệu có phù hợp với câu hỏi hay không.",
        ),
        (
            "The strongest claim they can carry is to {c}.",
            "Khẳng định mạnh nhất mà chúng có thể mang là {c}.",
        ),
        ("an undisclosed number of", "một số lượng không công bố"),
        ("the larger group", "nhóm lớn hơn"),
    ]
    for key, words in VERDICT_WORDS.items():
        vi = _VERDICTS_VI[key]
        found += [
            (
                f"The data are {words} for the question; the verdict accepted by the researcher.",
                f"Dữ liệu {vi}; kết luận đã được người nghiên cứu chấp nhận.",
            ),
            (
                f"The data are {words} for the question; the verdict has not been accepted by the "
                "researcher.",
                f"Dữ liệu {vi}; kết luận chưa được người nghiên cứu chấp nhận.",
            ),
        ]
    return found


def _lines() -> Templates:
    found: Templates = [
        ("\n  - For the research: {c}", "\n  - Đối với nghiên cứu: {c}"),
        (", researcher\n", ", người nghiên cứu\n"),
        (", agent\n", ", tác nhân\n"),
        ("(your words, request {r})", "(lời của bạn, yêu cầu {r})"),
        ("\n- How the people were recruited: ", "\n- Người tham gia được tuyển như thế nào: "),
        ("\n- When the data were collected: ", "\n- Dữ liệu được thu thập khi nào: "),
        ("\n- How {c} is measured: ", "\n- {c} được đo như thế nào: "),
        ("the documents say nothing.", "tài liệu không nói gì."),
        (
            "; a reading of the documents, not confirmed)",
            "; một cách đọc tài liệu, chưa được xác nhận)",
        ),
    ]
    found += [(f"\n- {en} of ", f"\n- {vi}") for en, vi in _CONFIRMED_KINDS_VI.items()]
    found += [
        (
            "confirmed at an earlier run on the same file, {at}",
            "đã xác nhận ở một lần chạy trước trên cùng tệp, {at}",
        ),
        # what code changed by itself
        (
            "\n- {c} ({k}): {h} lie outside {b}; it is a question variable, so the values stay and "
            "the analysis runs both ways",
            "\n- {c} ({k}): {h} nằm ngoài {b}; đây là một biến của câu hỏi, nên các giá trị được "
            "giữ nguyên và phân tích chạy theo cả hai cách",
        ),
        (
            "\n- {c} ({k}): {h} outside {b} were set to missing ({s}). To undo it, ask for "
            "undo_kind_fix on {c}",
            "\n- {c} ({k}): {h} nằm ngoài {b} đã được đặt thành giá trị thiếu ({s}). Để hoàn tác, "
            "hãy yêu cầu undo_kind_fix cho {c}",
        ),
        (
            "\n- {c} ({k}): the change was undone; the values stay",
            "\n- {c} ({k}): thay đổi đã được hoàn tác; các giá trị được giữ nguyên",
        ),
        (
            "\n- {c}: the kind {k} was refused: {r}",
            "\n- {c}: kiểu {k} bị từ chối: {r}",
        ),
        (
            "{c} does not hold numbers, and {k} is a number",
            "{c} không chứa số, còn {k} là một số",
        ),
        (
            "{c} was not read as dates, and {k} is a date",
            "{c} không được đọc là ngày, còn {k} là một ngày",
        ),
        (
            "{c} does not hold text, and {k} is text",
            "{c} không chứa văn bản, còn {k} là văn bản",
        ),
        ("{c} holds no value to read", "{c} không có giá trị nào để đọc"),
        (
            "more of {c} lies outside the limits of {k} than code may change: the column may be "
            "in another unit or of another kind",
            "phần của {c} nằm ngoài giới hạn của {k} nhiều hơn mức mã được phép thay đổi: cột có "
            "thể ở đơn vị khác hoặc thuộc loại khác",
        ),
        ("{a_c} of the {b_c} rows checked", "{a_c} trong {b_c} dòng đã kiểm tra"),
        ("almost all of the {b_c} rows checked", "gần như tất cả {b_c} dòng đã kiểm tra"),
        ("the range {lo} to {hi}", "khoảng từ {lo} đến {hi}"),
        ("the limit of at least {x}", "giới hạn tối thiểu {x}"),
        ("the limit of at most {x}", "giới hạn tối đa {x}"),
        # the codings of ordered labels, the variants, the groups of labels
        ("(cut off {b})", "(ngưỡng cắt {b})"),
        (
            ". Range {lo} to {hi}; confirmed by the researcher.",
            ". Khoảng từ {lo} đến {hi}; người nghiên cứu đã xác nhận.",
        ),
        (
            ". Range {lo} to {hi}; a proposal until the researcher confirms it.",
            ". Khoảng từ {lo} đến {hi}; chỉ là đề xuất cho đến khi người nghiên cứu xác nhận.",
        ),
        (
            " {k_n} labels too rare to list are not coded and read as missing, so the range covers "
            "the coded labels only.",
            " {k_n} nhãn quá hiếm để liệt kê không được mã hóa và được đọc là giá trị thiếu, nên "
            "khoảng giá trị chỉ bao gồm các nhãn đã mã hóa.",
        ),
        ("\n- Use {w} in place of {r}: ", "\n- Dùng {w} thay cho {r}: "),
        (
            " At least {n_n} rows fill it, against {q_n} for your question. This is an option; "
            "your question is not changed.",
            " Ít nhất {n_n} dòng có giá trị ở đó, so với {q_n} dòng cho câu hỏi của bạn. Đây chỉ "
            "là một lựa chọn; câu hỏi của bạn không bị thay đổi.",
        ),
        (
            "\n- {c}: proposal, no column was made: ",
            "\n- {c}: đề xuất, chưa tạo cột nào: ",
        ),
        (
            "({k_n} labels, at least {r_n} rows)",
            "({k_n} nhãn, ít nhất {r_n} dòng)",
        ),
        (
            "; other (rare) ({k_n} labels too rare to list, made by code)",
            "; other (rare) ({k_n} nhãn quá hiếm để liệt kê, do mã tạo ra)",
        ),
        (
            ". The researcher decides whether to use it.",
            ". Người nghiên cứu quyết định có dùng nó hay không.",
        ),
    ]
    return found


def _scope_notes() -> Templates:
    """What code writes after a number or a limit: which rows it was computed on, what the agent
    left as it is, the leads and checks handed on, the review's open findings, and the reasons of
    a pair that is not assessed."""
    parts = {"exploration": "khám phá", "confirmation": "xác nhận"}
    found: Templates = [
        (
            f"Computed on the {' and '.join(en)} rows of the split only.",
            f"Chỉ tính trên các dòng {' và '.join(parts[k] for k in en)} của phần chia dữ liệu.",
        )
        for en in (("exploration",), ("confirmation",), ("exploration", "confirmation"))
    ]
    found += [
        ("; left as it is: ", "; giữ nguyên: "),
        (
            "\n- Smallest effect the confirmation rows detect, {e}: ",
            "\n- Hiệu ứng nhỏ nhất mà các dòng xác nhận phát hiện được, {e}: ",
        ),
        (
            "(standard deviations of the outcome (approximate, before the method is chosen))",
            "(độ lệch chuẩn của kết quả (xấp xỉ, trước khi chọn phương pháp))",
        ),
        (
            "(correlation (approximate, before the method is chosen))",
            "(hệ số tương quan (xấp xỉ, trước khi chọn phương pháp))",
        ),
        ("(unit not stated)", "(chưa nêu đơn vị)"),
        (
            "\n- Leakage check: no column found that gives the outcome away",
            "\n- Kiểm tra rò rỉ: không tìm thấy cột nào làm lộ kết quả",
        ),
        (
            "\n- Leakage check: {n_n} columns flagged as giving the outcome away",
            "\n- Kiểm tra rò rỉ: {n_n} cột bị đánh dấu là làm lộ kết quả",
        ),
        (
            "\n- Leakage check: not applicable ({r})",
            "\n- Kiểm tra rò rỉ: không áp dụng ({r})",
        ),
        ("\n- Lead {c}: ", "\n- Manh mối {c}: "),
        ("left open by the agent: ", "tác tử để ngỏ: "),
        (
            "standardised difference across the exposure {x_w}",
            "chênh lệch chuẩn hóa theo yếu tố nghiên cứu {x_w}",
        ),
        ("p={p_w} with {t_item}", "p={p_w} với {t_item}"),
        ("p={p_w} given {g_item}", "p={p_w} khi đã tính {g_item}"),
        ("Statistics are read in: exploration rows.", "Thống kê được đọc trên: các dòng khám phá."),
        ("Statistics are read in: all rows.", "Thống kê được đọc trên: mọi dòng."),
        (
            "| Name | Valid (rows read) | Mean | SD | Min | P25 | Median | P75 | Max |",
            "| Tên | Hợp lệ (dòng đã đọc) | Trung bình | Độ lệch chuẩn | Nhỏ nhất | P25 | Trung vị "
            "| P75 | Lớn nhất |",
        ),
        ("describe: {c}: not described", "mô tả: {c}: chưa được mô tả"),
        (
            ZEROS_UNASSESSED.replace("{column}", "{c}"),
            "{c}: các số 0 của cột này chưa được đánh giá: chưa ghi nhận cách đọc nào về việc "
            "chúng là giá trị thật hay thay cho một phép đo không ai thực hiện",
        ),
        (
            ZEROS_RAISED.replace("{column}", "{c}"),
            "{c}: việc các số 0 của cột này là giá trị thật hay thay cho một phép đo không ai thực "
            "hiện đã được hỏi người nghiên cứu và chưa có câu trả lời; các số 0 vẫn nằm trong "
            "bảng, được đọc theo cả hai cách",
        ),
        (
            ZEROS_NOT_KNOWN.replace("{column}", "{c}"),
            "{c}: việc các số 0 của cột này là giá trị thật hay thay cho một phép đo không ai thực "
            "hiện đã được hỏi người nghiên cứu, người nghiên cứu trả lời là chưa biết; các số 0 "
            "vẫn nằm trong bảng, được đọc theo cả hai cách",
        ),
        (
            ZEROS_SUSPECTED.replace("{column}", "{c}"),
            "{c}: tác nhân đã đánh dấu 0 là một mã thiếu có thể có; ý nghĩa của nó vẫn chưa rõ và "
            "các giá trị vẫn nằm trong bảng.",
        ),
        (
            "the measurements have not been assessed for a mapped question",
            "các phép đo chưa được đánh giá cho một câu hỏi đã ánh xạ",
        ),
        (
            "the lead used {n_n} exploration rows; confirmation fitness awaits a design",
            "phép thăm dò dùng {n_n} dòng khám phá; mức phù hợp của phần xác nhận chờ một thiết kế",
        ),
        ("no grouping of rows is stated", "chưa nêu cách gộp các dòng"),
    ]
    words = {"major": "chính", "minor": "nhỏ", "blocking": "chặn", "unrated": "chưa xếp mức"}
    for en, vi in words.items():
        found += [
            (
                f"reviewer's {en} finding is open at hand-off: ",
                f"phát hiện mức {vi} của người rà soát còn mở khi bàn giao: ",
            ),
            (
                f"reviewer's {en} finding stands at hand-off: ",
                f"phát hiện mức {vi} của người rà soát vẫn được giữ khi bàn giao: ",
            ),
        ]
    found += [(f" withheld{mark} |", f" không hiển thị{mark} |") for mark in SOURCE_MARKS.values()]
    return found


def _templates() -> Templates:
    return [
        *with_some(
            [
                *_structure(),
                *_source_of_the_data(),
                *_audit(),
                *_attributes(),
                *_methods(),
                *_lines(),
            ]
        ),
        *_scope_notes(),
        *finding_words.TEMPLATES,
    ]


add_templates("vi", _templates())


def in_language(text: str, language: str) -> str:
    """``text`` with the words of the card in ``language``; unchanged for English or a language
    with no words."""
    if language == DEFAULT_LANGUAGE or language not in CATALOGS:
        return text
    return CATALOGS[language].text(text)
