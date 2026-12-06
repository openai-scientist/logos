"""The static lines of the lock question and its options, each in the language of the run.

Code writes each with ``say(key, language, **fields)``; a field is a name, a number or a line that
another part of the code gave. Every line here is a label, a frame or a fact over the records; what
the agent thinks of the design is its own ``explanation``, shown beside them."""

from __future__ import annotations

#: key -> (English, Vietnamese); ``{name}`` marks a field, the same names in both forms.
TEMPLATES: dict[str, tuple[str, str]] = {
    "scope_narrow": (
        "Lock the plan; try only my question",
        "Khóa kế hoạch; chỉ thử câu hỏi của tôi",
    ),
    "scope_wide": ("Lock the plan; also try subgroups", "Khóa kế hoạch; thử thêm nhóm con"),
    "scope_free": ("Lock the plan; try every direction", "Khóa kế hoạch; thử mọi hướng"),
    "does_narrow": (
        "Only your question: no subgroup, no extra variable; the fewest tests.",
        "Chỉ câu hỏi của bạn: không nhóm con, không biến thêm; ít phép kiểm nhất.",
    ),
    "does_wide": (
        "Your question plus subgroups and modifiers from the plan's columns; more tests, stricter "
        "BH correction.",
        "Câu hỏi của bạn cộng các nhóm con và biến điều biến từ các cột của kế hoạch; nhiều phép "
        "kiểm hơn, hiệu chỉnh BH chặt hơn.",
    ),
    "does_free": (
        "Every reasonable direction up to the tree caps; the most tests, the strictest BH "
        "correction.",
        "Mọi hướng hợp lý đến giới hạn của cây; nhiều phép kiểm nhất, hiệu chỉnh BH chặt nhất.",
    ),
    "option_object": ("I object: the plan is not right yet", "Tôi phản đối: kế hoạch chưa đúng"),
    "option_object_does": (
        "Nothing is locked; choose Other and type what is wrong, and it stays open until the "
        "agent has done it or declined it with a reason.",
        "Chưa khóa gì; hãy chọn Khác và gõ điều chưa đúng, nó còn mở cho đến khi agent làm xong "
        "hoặc từ chối kèm lý do.",
    ),
    "option_lock": ("Lock the test", "Khóa phép kiểm"),
    "option_lock_does": (
        "Type your teach-back sentence with it; the plan and programs are pinned.",
        "Gõ câu nhắc lại của bạn cùng lúc; kế hoạch và các chương trình được ghim lại.",
    ),
    "option_exploratory": (
        "Lock this plan as exploratory",
        "Khóa kế hoạch này như một kế hoạch khám phá",
    ),
    "option_exploratory_does": (
        "No result is a confirmatory claim; the confirmation rows stay spent. You are asked to "
        "lock it next, and the lock says which rows the tests read.",
        "Không kết quả nào là kết luận xác nhận; phần xác nhận vẫn coi như đã dùng. Bạn sẽ được "
        "hỏi khóa ngay sau đó, và câu hỏi khóa nói các phép kiểm đọc những dòng nào.",
    ),
    "lock_note": (
        "Locking records the plan before any result. It does not make the plan correct: a flaw in "
        "the plan stays in every result.",
        "Khóa là ghi lại kế hoạch trước mọi kết quả. Nó không làm kế hoạch đúng: một lỗi trong kế "
        "hoạch sẽ nằm trong mọi kết quả.",
    ),
    "teach_back_ask": (
        "Before you approve, type one sentence in your own words that says what this design can "
        "tell and what it cannot. The lock records it with the plan.",
        "Trước khi đồng ý, hãy gõ một câu bằng lời của bạn nói thiết kế này cho biết được gì và "
        "không cho biết được gì. Phép khóa ghi câu đó cùng kế hoạch.",
    ),
    "agent_choices": (
        "What the agent chose in this design, each with its reason. These are not your answers: to "
        "change one, answer no and type which.",
        "Điều agent đã chọn trong thiết kế này, mỗi điều kèm lý do. Đây không phải câu trả lời của "
        "bạn: muốn đổi một điều, hãy trả lời không và gõ điều nào.",
    ),
    "agent_reading": (
        "How the agent reads this design, in its own words. Code did not check these sentences; "
        "where they differ from the lines above, the lines above are the plan:",
        "Cách agent hiểu thiết kế này, bằng lời của chính nó. Code không kiểm các câu này; chỗ nào "
        "khác với các dòng ở trên thì các dòng ở trên là kế hoạch:",
    ),
    "gaps_head": (
        "Not done before the lock; the plan locks with each as a limit the result states:",
        "Chưa làm trước khi khóa; kế hoạch được khóa với từng điều này như một giới hạn mà kết "
        "quả nêu:",
    ),
    "asked_head": (
        "Your requests and where each stands:",
        "Yêu cầu của bạn và trạng thái từng yêu cầu:",
    ),
    "likely_head": (
        "What this plan is likely to conclude:",
        "Kế hoạch này có khả năng đi đến kết luận nào:",
    ),
    "set_aside": ("Set aside: {line}", "Gác lại: {line}"),
    "locks_first": (
        "Approving this locks the plan: the hypotheses, the methods, the columns adjusted for, the "
        "rows and their split, and the decision rules. What stays open is which directions are "
        "tried on the exploration rows, which you choose below. After the lock the plan changes "
        "only if you reopen it or a departure is recorded.",
        "Đồng ý là khóa kế hoạch: các giả thuyết, phương pháp, các cột điều chỉnh, các dòng và "
        "cách chia, cùng các quy tắc quyết định. Điều còn mở là những hướng sẽ thử trên các dòng "
        "khám phá, bạn chọn ở dưới. Sau khi khóa, kế hoạch chỉ đổi khi bạn mở lại khóa hoặc khi "
        "một sai lệch được ghi nhận.",
    ),
    "directions_head": (
        "Questions and approaches to try on the exploration rows:",
        "Câu hỏi và cách tiếp cận sẽ thử trên các dòng khám phá:",
    ),
    "no_model": ("no model yet", "chưa có mô hình"),
    "primary": (" (primary)", " (chính)"),
    "direction_line": (
        "- {hid}{primary}: {pair}; {family}, adjusting for {columns}{forks}",
        "- {hid}{primary}: {pair}; {family}, điều chỉnh theo {columns}{forks}",
    ),
    "forks": (", with {n} comparison design{s}", ", kèm {n} thiết kế so sánh"),
    "nothing": ("nothing", "không cột nào"),
    "columns_more": ("{names} and {n} more", "{names} và {n} cột nữa"),
    "more_questions": ("- and {n} more questions", "- và {n} câu hỏi nữa"),
    "rows_exploration": (
        "Rows: the exploration rows only{count}; no confirmation row is read and nothing is "
        "confirmed in this round.",
        "Dòng dữ liệu: chỉ các dòng khám phá{count}; không đọc dòng xác nhận nào và chưa xác nhận "
        "gì trong lượt này.",
    ),
    "rows_count": (" ({n} rows)", " ({n} dòng)"),
    "main_limits": ("Main limits:", "Hạn chế chính:"),
    "more_in_report": (
        "- and {n} more in the stage report",
        "- và {n} mục nữa trong báo cáo của bước này",
    ),
    "agent_reading_line": ("Agent's reading: {text}", "Cách agent hiểu: {text}"),
    "prior_look": (
        "Chosen {where}. The test accounts for that choice: it runs only on confirmation rows no "
        "try has touched.",
        "Đã chọn {where}. Phép kiểm tính đến lựa chọn đó: nó chỉ chạy trên các dòng xác nhận chưa "
        "lần thử nào chạm tới.",
    ),
    "after_tried": (
        "after {n} directions tried on the exploration rows",
        "sau {n} hướng đã thử trên các dòng khám phá",
    ),
    "from_tried": (
        "from the directions tried on the exploration rows",
        "từ các hướng đã thử trên các dòng khám phá",
    ),
    "no_margin": (
        "no smallest effect that matters is set, so the result gives a direction only and no "
        "power is measured (type 'margin {hid}: <number>' to set it)",
        "chưa đặt tác động nhỏ nhất đáng kể, nên kết quả chỉ cho một chiều hướng và không đo lực "
        "kiểm định (gõ 'margin {hid}: <số>' để đặt)",
    ),
    "detects": (
        "; smallest effect the design detects at power {power}: {mde}{unit}",
        "; tác động nhỏ nhất thiết kế phát hiện được với lực kiểm định {power}: {mde}{unit}",
    ),
    "power_unmeasured": ("; power is not measured", "; lực kiểm định chưa được đo"),
    "margin_unset": (
        "smallest effect that matters is not set{detects}",
        "tác động nhỏ nhất đáng kể chưa được đặt{detects}",
    ),
    "margin_set": (
        "smallest effect that matters {value}{unit}{detects}",
        "tác động nhỏ nhất đáng kể {value}{unit}{detects}",
    ),
    "adjusted_for": ("  Adjusted for: {columns}.", "  Điều chỉnh theo: {columns}."),
    "unadjusted_for": (
        "  Not adjusted for {columns}: related to the exposure, and nobody confirmed their order, "
        "so the claim stays an association. A family that adjusts is proposed if you judge them "
        "common causes of the exposure and the outcome.",
        "  Chưa điều chỉnh theo {columns}: liên quan đến yếu tố nghiên cứu và chưa ai xác nhận "
        "thứ tự, nên nhận định vẫn là liên hệ. Có thể dùng họ mô hình có điều chỉnh nếu bạn cho "
        "đó là nguyên nhân chung của yếu tố và kết quả.",
    ),
    "level_line": ("  Level {alpha}; {detect}.", "  Mức ý nghĩa {alpha}; {detect}."),
    "rows_line": ("Rows: {rows}.", "Dòng dữ liệu: {rows}."),
    "partition_unseen": (
        "Confirmation rows: no earlier run opened the results held for them.",
        "Phần xác nhận: chưa có lần chạy nào trước đó mở kết quả giữ cho phần này.",
    ),
    "partition_sealed": (
        "Confirmation rows: an earlier lock fixed them and no results were opened yet.",
        "Phần xác nhận: một lần khóa trước đã cố định phần này và chưa có kết quả nào được mở.",
    ),
    "partition_spent": (
        "Confirmation rows: {count} earlier run(s) on this file already opened the results held "
        "for them ({own} of them yours), so a test on them confirms nothing and the Platform "
        "refuses to lock one. You choose: lock an exploratory plan, or start again from a new "
        "version of the file.",
        "Phần xác nhận: {count} lần chạy trước trên tệp này đã mở kết quả giữ cho phần này "
        "({own} lần là của bạn), nên một phép kiểm trên đó không xác nhận được gì và Nền tảng từ "
        "chối khóa nó. Bạn quyết định: khóa một kế hoạch khám phá, hoặc bắt đầu lại từ một phiên "
        "bản mới của tệp.",
    ),
    "partition_reserve": (
        "Reserve rows: {n}, kept apart; no recorded lock has opened them.",
        "Phần dự trữ: {n} dòng, để riêng; chưa có lần khóa nào được ghi nhận đã mở chúng.",
    ),
    "partition_reserve_read": (
        "Reserve rows: {n}, read too: a plan on every row uses them, so no unseen rows are left "
        "for a later confirmation on this file.",
        "Phần dự trữ: {n} dòng, cũng được đọc: một kế hoạch trên mọi dòng dùng cả chúng, nên tệp "
        "này không còn dòng nào chưa xem cho một lần xác nhận sau.",
    ),
    "split_all_rows": (
        "no confirmation part, by your choice: every row is used, and every result is exploratory",
        "không có phần xác nhận, theo lựa chọn của bạn: mọi dòng đều được dùng, và mọi kết quả đều "
        "là khám phá",
    ),
    "split_all_rows_confirmation": (
        "no confirmatory claim, by your choice: the tests read the confirmation part, which an "
        "earlier run already opened, so every result is exploratory",
        "không có kết luận xác nhận, theo lựa chọn của bạn: các phép kiểm đọc phần xác nhận, phần "
        "mà một lần chạy trước đã mở, nên mọi kết quả đều là khám phá",
    ),
    "split_none": (
        "no split: all rows are used for the confirmatory test",
        "không chia: mọi dòng được dùng cho phép kiểm xác nhận",
    ),
    "split_counted": (
        "; the counts are the rows drawn into each part, and some rows of the file miss a cell of "
        "the question",
        "; số đếm là các dòng được rút vào từng phần, và một số dòng của tệp thiếu ô của câu hỏi",
    ),
    "you_decide": (
        "You decide: lock this test, and type one sentence in your own words that says what it "
        "can tell and what it cannot. Gaps and review points are in the stage report.",
        "Bạn quyết định: khóa phép kiểm này, và gõ một câu bằng lời của bạn nói nó cho biết được "
        "gì và không cho biết được gì. Các khoảng trống và điểm cần xem lại nằm trong báo cáo của "
        "bước này.",
    ),
    "no_first_answer": (
        "{hid}: no first answer ({reason})",
        "{hid}: chưa có câu trả lời đầu tiên ({reason})",
    ),
}


def say(key: str, language: str, **fields: object) -> str:
    """The text of ``key`` in ``language`` (``vi``, else English) with its ``fields``."""
    english, vietnamese = TEMPLATES[key]
    return (vietnamese if language == "vi" else english).format(**fields)
