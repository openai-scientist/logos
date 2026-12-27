"""The words of the writing gates (``gate_words``), in Vietnamese.

Code writes each line in English; the gate shows it through ``CATALOGS["vi"].text``. A fixed
sentence is a phrase; a line built from a template keeps the ids, labels, numbers and claim wording
it carries. Importing the module registers them.
"""

from __future__ import annotations

from logos_engine.i18n import add_templates, add_words

from logos_writing import gate_words as w

add_words(
    "vi",
    phrases={
        w.LOCK_ASK: (
            "Khóa các kết luận và cố định đồ thị? Sau khi cố định, câu nào nói nhiều hơn các kết "
            "luận này sẽ bị bước đọc lại phát hiện và gửi trả."
        ),
        w.LOCK_REFUSE: (
            "Để gửi trả, hãy viết một bình luận: giai đoạn quay lại bước axis cùng bình luận đó."
        ),
        w.READINESS_HEAD: "Gói kết quả còn thiếu những gì để viết bài:",
        w.LOCK_NO_SEND_BACK: (
            "Không còn lượt gửi trả nào cho các kết luận. Bình luận lúc này không đổi các kết "
            "luận: nó được giữ là một phát hiện còn mở của bạn, liệt kê ở đây và khi ký. Duyệt để "
            "khóa các kết luận như hiện có."
        ),
        w.OPEN_AT_LOCK: "Các phát hiện của bạn ở bước khóa kết luận khi không còn lượt gửi trả:",
        w.CLAIMS_HEAD: "Các kết luận sẽ khóa:",
        w.ANSWERED_HEAD: (
            "Khoảng trống mà một nguồn bạn đã đọc đã trả lời (trích dẫn phải nói đúng điều nguồn "
            "nói), được gửi trả để viết lại:"
        ),
        w.INCONSISTENT_HEAD: "Chỗ các kết luận sẽ khóa không khớp với bản ghi:",
        w.THREATS_HEAD: (
            "Các mối đe dọa tới tính hợp lệ của thiết kế, như hai người đọc xét trên bản ghi (muốn "
            "đổi một kết luận, hãy viết bình luận kèm lý do):"
        ),
        w.REOPEN_HEAD: (
            "Các quyết định khoa học đã có (muốn chọn cách khác cho một quyết định, hãy trả lời "
            "kèm reopen: quyết định, cách chọn và lý do; bài được viết lại từ bước ra quyết định "
            "đó):"
        ),
        w.PLAN_FAILS_HEAD: (
            "Các quy tắc cứng của kế hoạch lập luận đang không đạt (duyệt không khóa được kế hoạch "
            "khi còn quy tắc không đạt; kế hoạch quay lại bước statement cùng các lỗi này):"
        ),
        w.ASIDE_HEAD: (
            "Các giới hạn được cân là không làm đổi kết luận nào, ghi kèm lý do vào bảng phụ lục "
            "thay vì bàn trong bài (muốn giữ một giới hạn trong phần Limitations, hãy viết bình "
            "luận):"
        ),
        w.READING_WORDS["yes"]: "áp dụng",
        w.READING_WORDS["no"]: "không áp dụng",
        w.READING_WORDS["unclear"]: "bản ghi không cho biết có áp dụng hay không",
        w.CHECKED_FULL: "một phép kiểm của bản ghi kiểm nó",
        w.CHECKED_PART: "các phép kiểm của bản ghi chỉ kiểm một phần",
        w.CHECKED_NONE: "không phép kiểm nào của bản ghi kiểm nó",
        w.PLACE_LIMIT: "bài nêu nó là một giới hạn",
        w.PLACE_ASIDE: "để sang một bên",
        w.PLACE_LIST: "ghi vào danh sách việc còn mở để bạn kiểm",
        w.UNWRITTEN_HEAD: "Không viết trong bài:",
        "dropped by the researcher at the lock": "bị nhà nghiên cứu bỏ ra khi khóa",
        w.SIGN_ASK: (
            "Ký bản thảo? Bản thảo chỉ sẵn sàng để nộp khi không còn gì mở; hệ thống không bao giờ "
            "nộp thay bạn."
        ),
        w.STILL_OPEN: "Còn mở ngoài chữ ký của bạn:",
        w.PUT_BACK: (
            "Các đoạn bước kiểm cuối trả về câu chữ trước đó, nên thay đổi được yêu cầu ở đó không "
            "có trong bài:"
        ),
        w.DECIDE_ISSUES: (
            "Hãy quyết định từng vấn đề phản biện lớn còn mở (params.issues: {id: {decision, "
            "reason}}), kể cả khi để nó mở; bài chưa được ký khi còn một vấn đề chưa quyết định:"
        ),
        w.EDITOR: (
            "Biên tập viên nêu ra, chưa được kiểm chứng (xác nhận hoặc bác bỏ trong một bình luận):"
        ),
        w.BY_POLICY: "Được duyệt bởi chính sách của chế độ nhẹ, không phải bởi bạn:",
    },
)

add_templates(
    "vi",
    [
        (w.CEILING, "Trần kết luận cho phép nhiều nhất “{strength}”."),
        (w.CLAIM_LINE, "- {sid} ({type}, {label}): nhiều nhất “{strength}”"),
        (w.TEXT_LINE, "  Như bài sẽ viết: {text}"),
        (w.UNWRITTEN_LINE, "- {sid} ({type}) không được viết: {why}"),
        (w.MORE, "và {n} kết luận nữa; đọc tệp kết luận để xem tất cả."),
        (
            w.POLICY_LINE,
            "{name} được duyệt bởi chính sách của chế độ nhẹ, không phải bởi bạn: mọi quy tắc cứng "
            "của nó đều đạt. Muốn tự quyết, hãy chạy lại bước này; nó sẽ hỏi bạn.",
        ),
        (w.HARD_FAILING, "{n} quy tắc cứng không đạt"),
    ],
)
